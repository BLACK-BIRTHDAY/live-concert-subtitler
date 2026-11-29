#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Thin async wrapper over google-colab-cli v0.8.0 with L4->A100 chain & 3-min circuit breaker.

Supports:
  - `--task song-pack` (default production song offload): launches remote background bootstrap
    (installing deps + pre-downloading MelBand-RoFormer & Whisper models) concurrently with local
    44.1kHz 16-bit FLAC pre-encoding & chunked SHA-256 upload + per-song atomic `.ready` queue,
    running full-song `MelBand-RoFormer Kim FT2-bleedless` (ov=2) + CUDA FP16 `faster-whisper
    large-v3-turbo` (`beam_size=5`, `vad_filter=False`) + shared Stage 1.5 `recover_asr_gaps.py`,
    streaming back `align/asr/chXX_asr.json` (+ optional `chXX_raw_asr.json`) and 16kHz mono FLAC
    vocals decoded atomically to `audio/vocals_16k/chXX_vocals.wav`. Supports `--proj-dirs`
    multi-project batching in one Colab session, `--reuse-session` over warm sessions, and
    `--auto-fallback` per project on 180s circuit breaker (exit 42) or fatal mid-run disconnect.
  - `--task warmup`: provisions a GPU session early, launches background bootstrap + remote idle
    watchdog (`--idle-timeout-sec`), saves reusable session metadata (`warm_session.json`), and
    exits 0 immediately (or blocks with `--wait-ready`) so Stage 1 can run in parallel.
  - `--task separate`: batch MelBand-RoFormer vocal separation with bootstrap overlap, streaming
    `.ready` queue, multi-project batching, and atomic landing & resume.
  - `--task script`: arbitrary remote Python script with chunked upload/download & short-poll.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from lcs_common import (  # noqa: E402
    TOOL_ROOT,
    atomic_write_json,
    find_manifest_path,
    is_song_chapter,
    normalize_chapter_id,
    read_json,
    run_subprocess_utf8,
    setup_d_drive_env,
)


def _default_colab_exe() -> Path:
    env_exe = os.environ.get("LCS_COLAB_EXE")
    if env_exe:
        return Path(env_exe)
    sibling = TOOL_ROOT.parent / "colab-cli" / "Scripts" / "colab.exe"
    if sibling.exists():
        return sibling
    which = shutil.which("colab")
    if which:
        return Path(which)
    return sibling


def _default_colab_home() -> Path:
    env_home = os.environ.get("LCS_COLAB_HOME")
    if env_home:
        return Path(env_home)
    legacy = Path(r"D:\tmp_colab_runner\colab_home")
    if legacy.exists():
        return legacy
    return TOOL_ROOT / "cache" / "colab_home"


def _default_work_dir() -> Path:
    env_work = os.environ.get("LCS_COLAB_WORK_DIR")
    if env_work:
        return Path(env_work)
    return TOOL_ROOT / "tmp" / "colab_runner"


COLAB_EXE = _default_colab_exe()
DEFAULT_COLAB_HOME = _default_colab_home()
DEFAULT_WORK_DIR = _default_work_dir()
ASR_PYTHON = TOOL_ROOT / "venv" / "Scripts" / "python.exe"
ROCM_PYTHON = TOOL_ROOT / "venv_rocm" / "Scripts" / "python.exe"
LOCAL_SEP_SCRIPT = TOOL_ROOT / "scripts" / "separate_vocals_dml.py"
LOCAL_ASR_SCRIPT = TOOL_ROOT / "scripts" / "run_asr_batch.py"
LOCAL_GAP_SCRIPT = TOOL_ROOT / "scripts" / "recover_asr_gaps.py"
CIRCUIT_BREAKER_EXIT = 42
CHUNK_BYTES = 15 * 1024 * 1024
AUTH_ERR_RE = re.compile(
    r"(authorize colab-cli|Enter the authorization code|invalid_grant|unauthenticated|"
    r"\bHTTP\s*(?:401|403)\b|\b(?:401|403)\s+(?:Unauthorized|Forbidden)\b|"
    r"\bUnauthorized\b|No credentials)",
    re.I,
)
PROVISION_ERR_RE = re.compile(
    r"(\b(?:503|412)\b|Allocation refused|TooManyAssignments|precondition failed|"
    r"Service Unavailable|timed out|Connection was lost)",
    re.I,
)

REMOTE_BOOTSTRAP_STATUS = "/content/work/bootstrap_ready.json"
REMOTE_BOOTSTRAP_PID = "/content/work/bootstrap.pid"
REMOTE_BOOTSTRAP_LOG = "/content/work/bootstrap.log"
REMOTE_ACTIVE_LOCK = "/content/work/active_job.lock"
REMOTE_WATCHDOG_STATUS = "/content/work/warmup_watchdog.json"
REMOTE_WATCHDOG_PID = "/content/work/watchdog.pid"
REMOTE_WATCHDOG_LOG = "/content/work/watchdog.log"
REMOTE_UPLOAD_DONE = "/content/work/in/_upload_done.flag"
REMOTE_UPLOAD_ABORT = "/content/work/in/_upload_abort.flag"

REMOTE_BOOTSTRAP_WORKER = r'''
import glob, json, os, site, subprocess, sys, time, traceback
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
status_p = Path(cfg.get("status_file") or "/content/work/bootstrap_ready.json")
status_p.parent.mkdir(parents=True, exist_ok=True)
tmp_dir = Path(cfg.get("tmp_dir") or "/content/work/tmp")
tmp_dir.mkdir(parents=True, exist_ok=True)
model_name = str(cfg.get("model") or "mel_band_roformer_kim_ft2_bleedless_unwa.ckpt")
overlap = int(cfg.get("overlap", 2))
include_whisper = bool(cfg.get("include_whisper", True))
whisper_model = str(cfg.get("whisper_model") or "large-v3-turbo") if include_whisper else None

def write_bootstrap(state, stage=None, error=None):
    data = {
        "state": state,
        "stage": stage,
        "model": model_name,
        "whisper_model": whisper_model,
        "include_whisper": include_whisper,
        "error": error,
        "ts": time.time(),
    }
    tmp = status_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, status_p)

def _is_already_ready():
    if not status_p.exists():
        return False
    try:
        cur = json.loads(status_p.read_text(encoding="utf-8"))
    except Exception:
        return False
    if cur.get("state") != "ready":
        return False
    if cur.get("model") != model_name:
        return False
    if include_whisper and (not cur.get("include_whisper") or cur.get("whisper_model") != whisper_model):
        return False
    return True

try:
    if _is_already_ready():
        print("[bootstrap] Already ready with matching models; skipping.", flush=True)
        sys.exit(0)

    write_bootstrap("running", stage="pip_install")
    want = [("audio_separator", "audio-separator[gpu]"), ("soundfile", "soundfile")]
    if include_whisper:
        want.append(("faster_whisper", "faster-whisper"))
    pkgs = []
    for mod, pkg in want:
        try:
            __import__(mod)
        except ImportError:
            pkgs.append(pkg)
    if pkgs:
        print(f"[bootstrap] Installing remote packages: {pkgs}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)

    if not os.environ.get("_LCS_LD_READY"):
        lib_dirs = []
        for sp in site.getsitepackages() + [site.getusersitepackages()]:
            for d in sorted(glob.glob(os.path.join(sp, "nvidia", "*", "lib"))):
                if os.path.isdir(d) and d not in lib_dirs:
                    lib_dirs.append(d)
        if lib_dirs:
            cur_ld = os.environ.get("LD_LIBRARY_PATH", "")
            os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([cur_ld] if cur_ld else []))
            os.environ["_LCS_LD_READY"] = "1"
            os.execv(sys.executable, [sys.executable, "-u", *sys.argv])

    write_bootstrap("running", stage="download_roformer")
    import torch
    from audio_separator.separator import Separator

    print(f"[bootstrap] Pre-downloading MelBand-RoFormer ({model_name})...", flush=True)
    sep = Separator(
        model_file_dir=str(tmp_dir / "models"),
        output_dir=str(tmp_dir),
        output_format="WAV",
        output_single_stem="Vocals",
        use_autocast=True,
        use_soundfile=True,
        mdxc_params={"segment_size": 256, "override_model_segment_size": False, "batch_size": 8, "overlap": overlap},
    )
    sep.load_model(model_filename=model_name)
    del sep
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if include_whisper and whisper_model:
        write_bootstrap("running", stage="download_whisper")
        print(f"[bootstrap] Pre-downloading faster-whisper ({whisper_model})...", flush=True)
        try:
            from faster_whisper import download_model
            download_model(whisper_model)
        except Exception:
            from faster_whisper import WhisperModel
            _wm = WhisperModel(whisper_model, device="cpu", compute_type="int8")
            del _wm

    write_bootstrap("ready", stage="done")
    print("[bootstrap] READY.", flush=True)
except Exception:
    tb = traceback.format_exc()
    print(tb, flush=True)
    write_bootstrap("failed", stage="error", error=tb[-2000:])
    sys.exit(1)
'''

REMOTE_IDLE_WATCHDOG = r'''
import json, os, signal, sys, time
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
timeout_sec = max(1.0, float(cfg.get("timeout_sec", 600.0)))
lock_p = Path(cfg.get("lock_file") or "/content/work/active_job.lock")
status_p = Path(cfg.get("status_file") or "/content/work/warmup_watchdog.json")
boot_pid = cfg.get("bootstrap_pid")
poll_sec = max(0.5, float(cfg.get("poll_sec", 2.0)))
status_p.parent.mkdir(parents=True, exist_ok=True)

def write_wd(state, **extra):
    data = {"state": state, "timeout_sec": timeout_sec, "ts": time.time(), **extra}
    tmp = status_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, status_p)

deadline = time.monotonic() + timeout_sec
write_wd("armed")
while time.monotonic() < deadline:
    if lock_p.exists():
        write_wd("disarmed")
        print("[watchdog] active_job.lock detected; idle watchdog disarmed.", flush=True)
        sys.exit(0)
    time.sleep(min(poll_sec, max(0.2, deadline - time.monotonic())))

if lock_p.exists():
    write_wd("disarmed")
    print("[watchdog] active_job.lock detected at deadline; disarmed.", flush=True)
    sys.exit(0)

if isinstance(boot_pid, int) and boot_pid > 0:
    try:
        os.kill(boot_pid, signal.SIGTERM)
    except OSError:
        pass

write_wd("expired")
print(f"[watchdog] Idle timeout ({timeout_sec:.0f}s) expired without active_job.lock; exiting cleanly.", flush=True)
sys.exit(0)
'''

REMOTE_SEP_WORKER = r'''
import glob, json, os, shutil, site, subprocess, sys, time, traceback
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
status_p = Path(cfg["status_file"])
drive_dir = Path(cfg["drive_out_dir"]) if cfg.get("drive_out_dir") and Path("/content/drive/MyDrive").exists() else None
if drive_dir:
    try:
        drive_dir.mkdir(parents=True, exist_ok=True)
    except Exception as _dexc:
        print(f"[sep] WARN: Drive mirror unavailable ({_dexc}); continuing local-only.", flush=True)
        drive_dir = None
out_dir = Path(cfg["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
tmp_dir = Path(cfg["tmp_dir"]); tmp_dir.mkdir(parents=True, exist_ok=True)

def write_status(state, completed, current=None, error=None):
    data = {"state": state, "completed": completed, "total": len(cfg["jobs"]), "current": current, "error": error, "ts": time.time()}
    tmp = status_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, status_p)
    if drive_dir:
        try:
            dtmp = drive_dir / f".{status_p.name}.tmp"
            shutil.copy2(status_p, dtmp)
            os.replace(dtmp, drive_dir / status_p.name)
        except Exception as _dexc:
            print(f"[sep] WARN: Drive status copy failed: {_dexc}", flush=True)

def _pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0 or not os.path.exists(f"/proc/{pid}"):
        return False
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        return raw.rsplit(")", 1)[1].split()[0] != "Z"
    except Exception:
        return False

def wait_for_bootstrap():
    bpath_s = cfg.get("bootstrap_status_file")
    bpid = cfg.get("bootstrap_pid")
    if not bpath_s:
        return False
    bpath = Path(bpath_s)
    logged = False
    while True:
        if bpath.exists():
            try:
                bdata = json.loads(bpath.read_text(encoding="utf-8"))
            except Exception:
                bdata = None
            if isinstance(bdata, dict):
                st = bdata.get("state")
                if st == "ready":
                    print("[sep] Remote bootstrap is READY.", flush=True)
                    return True
                if st == "failed":
                    raise RuntimeError(f"Remote bootstrap failed: {bdata.get('error', 'unknown')}")
        if bpid is None:
            if not bpath.exists():
                return False
        elif not _pid_alive(bpid):
            if bpath.exists():
                try:
                    bdata = json.loads(bpath.read_text(encoding="utf-8"))
                    if isinstance(bdata, dict) and bdata.get("state") == "ready":
                        return True
                    if isinstance(bdata, dict) and bdata.get("state") == "failed":
                        raise RuntimeError(f"Remote bootstrap failed: {bdata.get('error', 'unknown')}")
                except RuntimeError:
                    raise
                except Exception:
                    pass
            print("[sep] WARN: bootstrap process exited without ready marker; falling back to inline install.", flush=True)
            return False
        if not logged:
            print("[sep] Waiting for background bootstrap to complete...", flush=True)
            logged = True
        time.sleep(0.5)

def ensure_deps_and_cuda_ld():
    pkgs = []
    for mod, pkg in (("audio_separator", "audio-separator[gpu]"), ("soundfile", "soundfile")):
        try:
            __import__(mod)
        except ImportError:
            pkgs.append(pkg)
    if pkgs:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    if not os.environ.get("_LCS_LD_READY"):
        lib_dirs = []
        for sp in site.getsitepackages() + [site.getusersitepackages()]:
            for d in sorted(glob.glob(os.path.join(sp, "nvidia", "*", "lib"))):
                if os.path.isdir(d) and d not in lib_dirs:
                    lib_dirs.append(d)
        if lib_dirs:
            cur_ld = os.environ.get("LD_LIBRARY_PATH", "")
            os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([cur_ld] if cur_ld else []))
            os.environ["_LCS_LD_READY"] = "1"
            os.execv(sys.executable, [sys.executable, "-u", *sys.argv])

completed = []
cur_key = None
try:
    write_status("installing", completed)
    wait_for_bootstrap()
    ensure_deps_and_cuda_ld()
    from audio_separator.separator import Separator
    write_status("loading_models", completed)
    sep = Separator(model_file_dir=str(tmp_dir / "models"), output_dir=str(tmp_dir), output_format="WAV",
                    output_single_stem="Vocals", use_autocast=True, use_soundfile=True,
                    mdxc_params={"segment_size": 256, "override_model_segment_size": False, "batch_size": 8, "overlap": int(cfg.get("overlap", 2))})
    sep.load_model(model_filename=cfg["model"])

    queue_mode = bool(cfg.get("queue_mode"))
    upload_done_p = Path(cfg["upload_done_file"]) if cfg.get("upload_done_file") else None
    upload_abort_p = Path(cfg["upload_abort_file"]) if cfg.get("upload_abort_file") else None
    pending_jobs = list(cfg["jobs"])
    waiting_logged = False

    def _job_ready(job):
        key = job.get("key") or job["chapter"]
        dst = out_dir / f"{key}_vocals.wav"
        if dst.exists() and dst.stat().st_size > 1024:
            return True
        rm = job.get("ready_marker")
        if rm:
            return Path(rm).exists() and Path(job["src"]).exists()
        return Path(job["src"]).exists()

    while pending_jobs:
        next_idx = 0 if not queue_mode else None
        if queue_mode:
            for i, j in enumerate(pending_jobs):
                if _job_ready(j):
                    next_idx = i
                    break
        if next_idx is None:
            if upload_abort_p and upload_abort_p.exists():
                raise RuntimeError("Local upload aborted before all inputs arrived.")
            if upload_done_p and upload_done_p.exists():
                for i, j in enumerate(pending_jobs):
                    if _job_ready(j):
                        next_idx = i
                        break
                if next_idx is None:
                    missing = [j.get("key") or j["chapter"] for j in pending_jobs]
                    raise RuntimeError(f"Upload finished but missing ready inputs for: {missing}")
            else:
                if not waiting_logged:
                    write_status("waiting_upload", completed)
                    waiting_logged = True
                time.sleep(0.5)
                continue

        waiting_logged = False
        job = pending_jobs.pop(next_idx)
        key = job.get("key") or job["chapter"]
        src, trim_sec = Path(job["src"]), job.get("trim_sec")
        cur_key = key
        dst = out_dir / f"{key}_vocals.wav"
        if dst.exists() and dst.stat().st_size > 1024:
            completed.append(key); write_status("running", completed, current=key); continue
        write_status("running", completed, current=key)
        inp = src
        if trim_sec is not None:
            inp = tmp_dir / f"{key}_trim.wav"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-t", f"{trim_sec:.3f}", "-c:a", "pcm_s24le", str(inp)], check=True)
        outs = sep.separate(str(inp))
        voc = Path(outs[0]) if Path(outs[0]).is_absolute() else tmp_dir / outs[0]
        if inp != src:
            inp.unlink(missing_ok=True)
        tmp16 = tmp_dir / f"{key}_16k.tmp.wav"
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(voc), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(tmp16)], check=True)
        os.replace(tmp16, dst); voc.unlink(missing_ok=True)
        if drive_dir:
            try:
                dtmp = drive_dir / f".{key}_vocals.tmp.wav"; shutil.copy2(dst, dtmp); os.replace(dtmp, drive_dir / f"{key}_vocals.wav")
            except Exception as _dexc:
                print(f"[sep] WARN: Drive copy failed for {key}: {_dexc}", flush=True)
        completed.append(key); write_status("running", completed, current=key)
    write_status("done", completed)
except Exception:
    tb = traceback.format_exc()
    print(tb, flush=True)
    write_status("failed", completed, current=cur_key, error=tb[-2000:])
    sys.exit(1)
'''

REMOTE_SONGPACK_WORKER = r'''
import glob, json, os, shutil, site, subprocess, sys, time, traceback
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
status_p = Path(cfg["status_file"])
drive_dir = Path(cfg["drive_out_dir"]) if cfg.get("drive_out_dir") and Path("/content/drive/MyDrive").exists() else None
if drive_dir:
    try:
        drive_dir.mkdir(parents=True, exist_ok=True)
    except Exception as _dexc:
        print(f"[song-pack] WARN: Drive mirror unavailable ({_dexc}); continuing local-only.", flush=True)
        drive_dir = None
out_dir = Path(cfg["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
tmp_dir = Path(cfg["tmp_dir"]); tmp_dir.mkdir(parents=True, exist_ok=True)

def write_status(state, completed, raw_completed, current=None, error=None):
    data = {
        "state": state,
        "completed": completed,
        "raw_completed": raw_completed,
        "total": len(cfg["jobs"]),
        "current": current,
        "error": error,
        "ts": time.time(),
    }
    tmp = status_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, status_p)
    if drive_dir:
        try:
            dtmp = drive_dir / f".{status_p.name}.tmp"
            shutil.copy2(status_p, dtmp)
            os.replace(dtmp, drive_dir / status_p.name)
        except Exception as _dexc:
            print(f"[song-pack] WARN: Drive status copy failed: {_dexc}", flush=True)

def _pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0 or not os.path.exists(f"/proc/{pid}"):
        return False
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        return raw.rsplit(")", 1)[1].split()[0] != "Z"
    except Exception:
        return False

def wait_for_bootstrap():
    bpath_s = cfg.get("bootstrap_status_file")
    bpid = cfg.get("bootstrap_pid")
    if not bpath_s:
        return False
    bpath = Path(bpath_s)
    logged = False
    while True:
        if bpath.exists():
            try:
                bdata = json.loads(bpath.read_text(encoding="utf-8"))
            except Exception:
                bdata = None
            if isinstance(bdata, dict):
                st = bdata.get("state")
                if st == "ready":
                    print("[song-pack] Remote bootstrap is READY.", flush=True)
                    return True
                if st == "failed":
                    raise RuntimeError(f"Remote bootstrap failed: {bdata.get('error', 'unknown')}")
        if bpid is None:
            if not bpath.exists():
                return False
        elif not _pid_alive(bpid):
            if bpath.exists():
                try:
                    bdata = json.loads(bpath.read_text(encoding="utf-8"))
                    if isinstance(bdata, dict) and bdata.get("state") == "ready":
                        return True
                    if isinstance(bdata, dict) and bdata.get("state") == "failed":
                        raise RuntimeError(f"Remote bootstrap failed: {bdata.get('error', 'unknown')}")
                except RuntimeError:
                    raise
                except Exception:
                    pass
            print("[song-pack] WARN: bootstrap process exited without ready marker; falling back to inline install.", flush=True)
            return False
        if not logged:
            print("[song-pack] Waiting for background bootstrap to complete...", flush=True)
            logged = True
        time.sleep(0.5)

def ensure_deps_and_cuda_ld():
    pkgs = []
    for mod, pkg in (("audio_separator", "audio-separator[gpu]"), ("faster_whisper", "faster-whisper"), ("soundfile", "soundfile")):
        try:
            __import__(mod)
        except ImportError:
            pkgs.append(pkg)
    if pkgs:
        print(f"[song-pack] Installing remote packages: {pkgs}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    if not os.environ.get("_LCS_LD_READY"):
        lib_dirs = []
        for sp in site.getsitepackages() + [site.getusersitepackages()]:
            for d in sorted(glob.glob(os.path.join(sp, "nvidia", "*", "lib"))):
                if os.path.isdir(d) and d not in lib_dirs:
                    lib_dirs.append(d)
        if lib_dirs:
            cur_ld = os.environ.get("LD_LIBRARY_PATH", "")
            os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([cur_ld] if cur_ld else []))
            os.environ["_LCS_LD_READY"] = "1"
            os.execv(sys.executable, [sys.executable, "-u", *sys.argv])

def transcribe_cuda(model, audio_path: Path, tag: str, whisper_model_name: str, compute_type: str, device: str = "cuda", audio_name: str | None = None) -> dict:
    import soundfile as sf
    t0 = time.perf_counter()
    # Read 16kHz mono float32 ndarray directly via soundfile to bypass PyAV (av>=16 metadata_errors bug on Colab Py3.13)
    y, sr = sf.read(str(audio_path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    assert sr == 16000, f"Expected 16kHz wav, got {sr}Hz for {audio_path}"
    dur_sec = float(len(y)) / float(sr)
    segs_iter, info = model.transcribe(
        y,
        language="ja",
        beam_size=5,
        vad_filter=False,
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    segments = []
    word_count = 0
    prob_sum = 0.0
    for s in segs_iter:
        words = []
        for w in (s.words or []):
            p = float(w.probability)
            words.append({"start": round(float(w.start), 3), "end": round(float(w.end), 3), "word": w.word, "prob": round(p, 3)})
            word_count += 1
            prob_sum += p
        segments.append({
            "start": round(float(s.start), 3),
            "end": round(float(s.end), 3),
            "text": s.text.strip(),
            "avg_logprob": round(float(s.avg_logprob), 3),
            "no_speech_prob": round(float(s.no_speech_prob), 3),
            "words": words,
        })
    dt = time.perf_counter() - t0
    mean_p = round(prob_sum / word_count, 3) if word_count else 0.0
    actual_dur = float(getattr(info, "duration", 0.0) or dur_sec)
    return {
        "tag": tag,
        "audio": audio_name or str(audio_path.name),
        "duration": round(actual_dur, 3),
        "model": whisper_model_name,
        "device": device,
        "compute_type": compute_type,
        "backend": "colab_song_pack",
        "vad_filter": False,
        "condition_on_previous_text": False,
        "elapsed_sec": round(dt, 2),
        "speed_x": round(actual_dur / dt, 2) if dt > 0 else 0.0,
        "segment_count": len(segments),
        "word_count": word_count,
        "mean_word_prob": mean_p,
        "segments": segments,
    }

completed = []
raw_completed = []
cur_key = None
try:
    write_status("installing", completed, raw_completed)
    wait_for_bootstrap()
    ensure_deps_and_cuda_ld()

    sys.path.insert(0, "/content/work")
    import torch
    import recover_asr_gaps
    from audio_separator.separator import Separator
    from faster_whisper import WhisperModel

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[song-pack] GPU={gpu_name} | loading MelBand-RoFormer (ov={cfg['overlap']}) & Whisper ({cfg['whisper_model']})...", flush=True)
    write_status("loading_models", completed, raw_completed)

    sep = Separator(
        model_file_dir=str(tmp_dir / "models"),
        output_dir=str(tmp_dir),
        output_format="WAV",
        output_single_stem="Vocals",
        use_autocast=True,
        use_soundfile=True,
        mdxc_params={"segment_size": 256, "override_model_segment_size": False, "batch_size": 8, "overlap": int(cfg["overlap"])},
    )
    sep.load_model(model_filename=cfg["model"])

    w_dev = "cuda" if torch.cuda.is_available() else "cpu"
    w_ctype = "float16" if w_dev == "cuda" else "int8"
    wmodel = WhisperModel(cfg["whisper_model"], device=w_dev, compute_type=w_ctype)

    queue_mode = bool(cfg.get("queue_mode"))
    upload_done_p = Path(cfg["upload_done_file"]) if cfg.get("upload_done_file") else None
    upload_abort_p = Path(cfg["upload_abort_file"]) if cfg.get("upload_abort_file") else None
    pending_jobs = list(cfg["jobs"])
    waiting_logged = False

    def _job_ready(job):
        key = job.get("key") or job["chapter"]
        do_raw = bool(job.get("do_raw"))
        dst_flac = out_dir / f"{key}_vocals.flac"
        dst_asr = out_dir / f"{key}_asr.json"
        dst_raw = out_dir / f"{key}_raw_asr.json"
        if dst_flac.exists() and dst_asr.exists() and (not do_raw or dst_raw.exists()):
            return True
        rm = job.get("ready_marker")
        if rm:
            return Path(rm).exists() and Path(job["src"]).exists()
        return Path(job["src"]).exists()

    while pending_jobs:
        next_idx = 0 if not queue_mode else None
        if queue_mode:
            for i, j in enumerate(pending_jobs):
                if _job_ready(j):
                    next_idx = i
                    break
        if next_idx is None:
            if upload_abort_p and upload_abort_p.exists():
                raise RuntimeError("Local upload aborted before all inputs arrived.")
            if upload_done_p and upload_done_p.exists():
                for i, j in enumerate(pending_jobs):
                    if _job_ready(j):
                        next_idx = i
                        break
                if next_idx is None:
                    missing = [j.get("key") or j["chapter"] for j in pending_jobs]
                    raise RuntimeError(f"Upload finished but missing ready inputs for: {missing}")
            else:
                if not waiting_logged:
                    write_status("waiting_upload", completed, raw_completed)
                    waiting_logged = True
                time.sleep(0.5)
                continue

        waiting_logged = False
        job = pending_jobs.pop(next_idx)
        key = job.get("key") or job["chapter"]
        ch = job["chapter"]
        cur_key = key
        src = Path(job["src"])
        do_raw = bool(job.get("do_raw"))
        dst_flac = out_dir / f"{key}_vocals.flac"
        dst_asr = out_dir / f"{key}_asr.json"
        dst_raw = out_dir / f"{key}_raw_asr.json"
        if dst_flac.exists() and dst_asr.exists() and (not do_raw or dst_raw.exists()):
            completed.append(key)
            if do_raw:
                raw_completed.append(key)
            write_status("running", completed, raw_completed, current=key)
            continue

        t_ch = time.perf_counter()
        write_status("running", completed, raw_completed, current=key)
        outs = sep.separate(str(src))
        voc_full = Path(outs[0]) if Path(outs[0]).is_absolute() else tmp_dir / outs[0]

        voc16_wav = tmp_dir / f"{key}_vocals_16k.wav"
        voc16_tmp_flac = tmp_dir / f"{key}_vocals_16k.tmp.flac"
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(voc_full),
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(voc16_wav),
            "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", "-c:a", "flac", "-compression_level", "5", str(voc16_tmp_flac),
        ], check=True)
        voc_full.unlink(missing_ok=True)
        os.replace(voc16_tmp_flac, dst_flac)

        payload = transcribe_cuda(wmodel, voc16_wav, ch, cfg["whisper_model"], w_ctype, device=w_dev, audio_name=f"{ch}_vocals_16k.wav")
        tmp_asr = tmp_dir / f"{key}_asr.tmp.json"
        tmp_asr.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        gap_rep = recover_asr_gaps.process_chapter_paths(wmodel, ch, voc16_wav, tmp_asr)
        os.replace(tmp_asr, dst_asr)
        voc16_wav.unlink(missing_ok=True)
        try:
            post_asr = json.loads(dst_asr.read_text(encoding="utf-8"))
            post_words = int(post_asr.get("word_count", payload["word_count"]))
            post_mean_p = float(post_asr.get("mean_word_prob", payload["mean_word_prob"]))
        except Exception:
            post_words = payload["word_count"]
            post_mean_p = payload["mean_word_prob"]

        if do_raw:
            raw16_wav = tmp_dir / f"{key}_raw_16k.wav"
            subprocess.run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
                "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(raw16_wav),
            ], check=True)
            raw_payload = transcribe_cuda(wmodel, raw16_wav, f"{ch}_raw", cfg["whisper_model"], w_ctype, device=w_dev, audio_name=f"{ch}_raw_16k.wav")
            tmp_raw = tmp_dir / f"{key}_raw_asr.tmp.json"
            tmp_raw.write_text(json.dumps(raw_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp_raw, dst_raw)
            raw16_wav.unlink(missing_ok=True)
            raw_completed.append(key)

        if drive_dir:
            for p in ([dst_flac, dst_asr] + ([dst_raw] if do_raw else [])):
                try:
                    dtmp = drive_dir / f".{p.name}.tmp"
                    shutil.copy2(p, dtmp)
                    os.replace(dtmp, drive_dir / p.name)
                except Exception as _dexc:
                    print(f"[song-pack] WARN: Drive copy failed for {p.name}: {_dexc}", flush=True)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        completed.append(key)
        print(
            f"[song-pack] DONE {key} ({ch}): total={time.perf_counter()-t_ch:.1f}s | "
            f"asr_words={post_words} mean_p={post_mean_p:.3f} "
            f"gap_rec={gap_rep.get('recovered_segs', 0)} flac={dst_flac.stat().st_size/1e6:.2f}MB",
            flush=True,
        )
        write_status("running", completed, raw_completed, current=key)

    write_status("done", completed, raw_completed)
except Exception:
    tb = traceback.format_exc()
    print(tb, flush=True)
    write_status("failed", completed, raw_completed, current=cur_key, error=tb[-2000:])
    sys.exit(1)
'''


def normalize_ch_id(token: str) -> str:
    return normalize_chapter_id(token)


def resolve_gpu_chain(gpu_arg: str | None, gpu_chain_arg: str | None) -> list[str]:
    if gpu_chain_arg:
        chain = [g.strip().upper() for g in gpu_chain_arg.split(",") if g.strip()]
        if chain:
            return chain
    if gpu_arg:
        return [gpu_arg.strip().upper()]
    return ["L4", "A100"]


def prepare_upload_flac(src: Path, dst: Path, trim_sec: float | None = None) -> Path:
    """Pre-encode stereo audio to 44.1kHz 16-bit FLAC (with optional tail trim) for fast lossless upload."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.flac")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src)]
    if trim_sec is not None:
        cmd += ["-t", f"{trim_sec:.3f}"]
    cmd += ["-ar", "44100", "-sample_fmt", "s16", "-c:a", "flac", "-compression_level", "5", str(tmp)]
    res = run_subprocess_utf8(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg pre-encode failed for {src}: {res.stderr}")
    os.replace(tmp, dst)
    return dst


def decode_vocals_flac_to_wav(flac_path: Path, wav_path: Path) -> None:
    """Decode downloaded 16kHz mono FLAC vocals to atomic 16kHz PCM WAV for align_lyrics.py & Verifier."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = wav_path.with_suffix(".tmp.wav")
    res = run_subprocess_utf8(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(flac_path), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(tmp)],
        capture_output=True, text=True,
    )
    if res.returncode != 0 or not tmp.exists() or tmp.stat().st_size <= 1024:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg decode failed for {flac_path}: {res.stderr}")
    os.replace(tmp, wav_path)
    flac_path.unlink(missing_ok=True)


def is_songpack_chapter_landed(ch: str, vocals_dir: Path, asr_dir: Path, need_raw: bool = False) -> bool:
    wav_p = vocals_dir / f"{ch}_vocals.wav"
    asr_p = asr_dir / f"{ch}_asr.json"
    if not (wav_p.exists() and wav_p.stat().st_size > 1024 and asr_p.exists()):
        return False
    try:
        data = read_json(asr_p)
        if not data.get("gap_recovery_applied"):
            return False
    except Exception:
        return False
    if need_raw and not (asr_dir / f"{ch}_raw_asr.json").exists():
        return False
    return True


def load_manifest_chapters(proj: Path, chapters_arg: str | None) -> tuple[list[str], dict[str, float], Path]:
    mf_p = find_manifest_path(proj)
    manifest = read_json(mf_p) if mf_p.exists() else {}
    in_dir = next(
        (d for d in (proj / "audio" / "chapters_flac", proj / "audio" / "chapters_wav", proj / "audio" / "chapters_16k") if d.exists()),
        proj / "audio" / "chapters_flac",
    )
    trims: dict[str, float] = {}
    for c in manifest.get("chapters", []):
        if c.get("tail_trim_sec") is None:
            continue
        raw_id = str(c.get("chapter_id") or c.get("id") or "")
        if not raw_id:
            continue
        val = float(c["tail_trim_sec"])
        trims[raw_id] = val
        norm_id = normalize_chapter_id(raw_id)
        if norm_id:
            trims.setdefault(norm_id, val)
    if chapters_arg:
        targets = [normalize_chapter_id(c) for c in chapters_arg.split(",") if c.strip()]
    else:
        targets = [
            normalize_chapter_id(c.get("chapter_id") or c.get("id"))
            for c in manifest.get("chapters", [])
            if is_song_chapter(c)
        ]
    targets = [t for t in targets if t]
    return targets, trims, in_dir


def resolve_project_dirs(proj_dir: Path | None, proj_dirs: list[Path] | None) -> list[Path]:
    """Combine --proj-dir and --proj-dirs into an ordered deduplicated list of resolved paths."""
    raw: list[Path] = []
    if proj_dir is not None:
        raw.append(proj_dir)
    if proj_dirs:
        raw.extend(proj_dirs)
    out: list[Path] = []
    seen: set[str] = set()
    for p in raw:
        rp = p.resolve()
        norm = os.path.normcase(str(rp))
        if norm not in seen:
            seen.add(norm)
            out.append(rp)
    return out


def collect_project_jobs(
    proj_dirs: list[Path],
    task: str,
    *,
    chapters_arg: str | None = None,
    raw_chapters_arg: str | None = None,
    force: bool = False,
    vocals_dir_override: Path | None = None,
    asr_dir_override: Path | None = None,
) -> tuple[list[dict], int]:
    """Collect pending song chapters across 1 or more project directories into one unified job list.

    Single-project mode uses plain chapter IDs (e.g. ``ch02``) as remote job keys for full
    backward compatibility; multi-project mode prefixes unique keys ``p{idx}_{ch}`` (e.g. ``p0_ch02``).
    """
    multi = len(proj_dirs) > 1
    raw_set = {normalize_chapter_id(c) for c in (raw_chapters_arg or "").split(",") if c.strip()}
    pending_jobs: list[dict] = []
    total_targets = 0

    for proj_idx, proj in enumerate(proj_dirs):
        targets, trims, in_dir = load_manifest_chapters(proj, chapters_arg)
        total_targets += len(targets)
        vocals_dir = (vocals_dir_override if (vocals_dir_override and not multi) else (proj / "audio" / "vocals_16k"))
        asr_dir = (asr_dir_override if (asr_dir_override and not multi) else (proj / "align" / "asr"))
        vocals_dir.mkdir(parents=True, exist_ok=True)
        if task == "song-pack":
            asr_dir.mkdir(parents=True, exist_ok=True)

        for ch in targets:
            do_raw = ch in raw_set
            if task == "song-pack":
                already = (not force) and is_songpack_chapter_landed(ch, vocals_dir, asr_dir, need_raw=do_raw)
            else:
                already = (not force) and (vocals_dir / f"{ch}_vocals.wav").exists()
            if already:
                continue
            src = next((in_dir / f"{ch}{ext}" for ext in (".flac", ".wav") if (in_dir / f"{ch}{ext}").exists()), None)
            if not src:
                raise FileNotFoundError(f"Missing source audio for {ch} in {in_dir}")
            key = f"p{proj_idx}_{ch}" if multi else ch
            pending_jobs.append({
                "proj_idx": proj_idx,
                "proj_dir": proj,
                "chapter": ch,
                "key": key,
                "src_local": src,
                "trim_sec": trims.get(ch),
                "do_raw": do_raw,
                "vocals_dir": vocals_dir,
                "asr_dir": asr_dir,
            })

    return pending_jobs, total_targets


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


class ColabRunner:
    def __init__(self, colab_exe: Path, work_dir: Path, session: str, colab_home: Path | None = None):
        self.colab_exe = colab_exe
        self.work_dir = work_dir
        self.session = session
        self.home = Path(colab_home).resolve() if colab_home is not None else DEFAULT_COLAB_HOME.resolve()
        self.scratch_dir = self.work_dir / "tmp" / re.sub(r"[^A-Za-z0-9._-]+", "_", session)
        self.cfg = self.home / "sessions.json"
        self._stopped = False
        for d in (self.home, self.scratch_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.env = os.environ.copy()
        self.env.update({
            "USERPROFILE": str(self.home), "HOME": str(self.home),
            "TEMP": str(self.scratch_dir), "TMP": str(self.scratch_dir), "TMPDIR": str(self.scratch_dir),
            "COLAB_CLI_REQUEST_TIMEOUT": "60",
        })

    def cli(self, *args: str, timeout: float = 120.0, stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
        cmd = [str(self.colab_exe), "--config", str(self.cfg), *args]
        try:
            return run_subprocess_utf8(
                cmd, input=stdin_text, text=True, capture_output=True, env=self.env, timeout=timeout,
            )
        except subprocess.TimeoutExpired as e:
            out_s = e.stdout if isinstance(e.stdout, str) else (e.stdout.decode("utf-8", "replace") if e.stdout else "")
            return subprocess.CompletedProcess(cmd, 124, stdout=out_s, stderr=f"Command timed out after {timeout:.1f}s")

    def exec_py(self, code: str, timeout: float = 45.0, retries: int = 3) -> subprocess.CompletedProcess[str]:
        last = subprocess.CompletedProcess([], 1, "", "exec not attempted")
        eff_timeout = max(5.0, float(timeout))
        for i in range(max(1, int(retries))):
            last = self.cli(
                "exec", "-s", self.session, "--timeout", str(int(eff_timeout)),
                stdin_text=code, timeout=eff_timeout + 15.0,
            )
            if last.returncode == 0:
                return last
            if i + 1 < retries and any(k in (last.stdout + last.stderr) for k in ("Connection was lost", "timed out", "Timeout", "502", "503")):
                time.sleep(2 * (i + 1))
                continue
            break
        return last

    def provision(self, gpu: str, high_mem: bool, timeout_sec: float) -> tuple[bool, str]:
        deadline = time.monotonic() + timeout_sec
        attempt = 0
        while True:
            rem = deadline - time.monotonic()
            if rem <= 5:
                return False, f"Provision circuit breaker tripped on {gpu} after {timeout_sec:.0f}s"
            attempt += 1
            self._stopped = False
            args = ["new", "-s", self.session] + (["--gpu", gpu] if gpu.upper() != "CPU" else []) + (["--high-mem"] if high_mem else [])
            res = self.cli(*args, timeout=min(rem, 90.0))
            out = (res.stdout + "\n" + res.stderr).strip()
            if res.returncode == 0:
                rem_after_new = deadline - time.monotonic()
                if rem_after_new <= 5.0:
                    self.stop(timeout=max(5.0, min(15.0, rem_after_new)))
                    return False, f"Provision circuit breaker tripped on {gpu} during readiness check after {timeout_sec:.0f}s"
                time.sleep(min(2.5, max(0.0, rem_after_new - 5.0)))
                rem_ping = deadline - time.monotonic()
                if rem_ping <= 4.0:
                    self.stop(timeout=max(5.0, min(15.0, rem_ping)))
                    return False, f"Provision circuit breaker tripped on {gpu} before ping after {timeout_sec:.0f}s"
                ping_timeout = min(25.0, max(5.0, rem_ping - 5.0))
                ping_retries = max(1, min(3, int(rem_ping // max(10.0, ping_timeout))))
                ping = self.exec_py(
                    "import os; os.makedirs('/content/work', exist_ok=True); print('COLAB_PING_OK')",
                    timeout=ping_timeout,
                    retries=ping_retries,
                )
                if ping.returncode == 0 and "COLAB_PING_OK" in ping.stdout:
                    return True, out
                out = (ping.stdout + "\n" + ping.stderr).strip()
                self.stop(timeout=max(5.0, min(20.0, deadline - time.monotonic())))
            if AUTH_ERR_RE.search(out):
                return False, f"Auth error (immediate circuit break): {out[:300]}"
            if res.returncode == 124:
                # google-colab-cli #263: a client-timed-out `colab new` may still allocate an orphan VM server-side
                self.stop(timeout=max(5.0, min(20.0, deadline - time.monotonic())))
            if not PROVISION_ERR_RE.search(out) and res.returncode != 124:
                return False, f"Provision failed on {gpu} (attempt {attempt}): {out[:300]}"
            wait = min(10 * attempt, max(0.0, deadline - time.monotonic() - 10))
            if wait <= 0:
                return False, f"Provision circuit breaker tripped on {gpu} after {timeout_sec:.0f}s: {out[:300]}"
            print(f"[colab-async] Provision {gpu} retry #{attempt} in {wait:.0f}s ({out.splitlines()[-1] if out else res.returncode})", flush=True)
            time.sleep(wait)

    def provision_chain(self, gpus: list[str], high_mem: bool, timeout_sec: float) -> tuple[bool, str, str | None]:
        """Try GPUs in order (e.g. L4 -> A100) within a single hard timeout_sec budget."""
        overall_deadline = time.monotonic() + timeout_sec
        errors: list[str] = []
        n = max(1, len(gpus))
        for idx, gpu in enumerate(gpus):
            rem_total = overall_deadline - time.monotonic()
            if rem_total <= 5:
                break
            remaining_gpus = n - idx
            slice_sec = rem_total if remaining_gpus == 1 else min(rem_total, max(15.0, rem_total / remaining_gpus))
            print(f"[colab-async] Provisioning {gpu} ({idx+1}/{n}, budget {slice_sec:.0f}s / total rem {rem_total:.0f}s)...", flush=True)
            ok, msg = self.provision(gpu, high_mem, slice_sec)
            if ok:
                return True, msg, gpu
            errors.append(f"{gpu}: {msg}")
            if AUTH_ERR_RE.search(msg):
                return False, msg, None
            self.stop(timeout=max(5.0, min(20.0, overall_deadline - time.monotonic())))
            if idx + 1 < n:
                print(f"[colab-async] {gpu} unavailable ({msg[:140]}); stepping to next GPU {gpus[idx+1]}...", flush=True)
        return False, " | ".join(errors) or f"Provision circuit breaker tripped after {timeout_sec:.0f}s", None

    def ping_session(self, timeout_sec: float = 20.0) -> tuple[bool, str]:
        """Ping an existing Colab session to check if it is alive and ready."""
        ping = self.exec_py(
            "import os; os.makedirs('/content/work', exist_ok=True); print('COLAB_PING_OK')",
            timeout=max(5.0, float(timeout_sec)),
            retries=2,
        )
        out = (ping.stdout + "\n" + ping.stderr).strip()
        if ping.returncode == 0 and "COLAB_PING_OK" in ping.stdout:
            self._stopped = False
            return True, out
        return False, out

    def acquire_session(
        self,
        gpus: list[str],
        high_mem: bool,
        timeout_sec: float,
        *,
        reuse_session: bool = False,
    ) -> tuple[bool, str, str | None, bool]:
        """Reuse an existing session via ping when requested, cleanly falling back to provision_chain()."""
        if reuse_session:
            print(f"[colab-async] Pinging existing session {self.session} for reuse...", flush=True)
            ok_ping, ping_msg = self.ping_session(timeout_sec=min(25.0, max(8.0, timeout_sec * 0.2)))
            if ok_ping:
                return True, ping_msg, "REUSED", True
            print(
                f"[colab-async] Warm session {self.session} unreachable ({ping_msg[:140]}); "
                "falling back to fresh provision_chain()...",
                flush=True,
            )
            if AUTH_ERR_RE.search(ping_msg):
                return False, f"Auth error (immediate circuit break): {ping_msg[:300]}", None, False
        ok, msg, chosen_gpu = self.provision_chain(gpus, high_mem, timeout_sec)
        return ok, msg, chosen_gpu, False

    def touch_active_job_lock(self, job_tag: str = "") -> bool:
        """Atomically write /content/work/active_job.lock to disarm any warmup idle watchdog."""
        payload = json.dumps({"session": self.session, "job": job_tag, "ts": time.time()}, ensure_ascii=False)
        code = (
            f"import os\n"
            f"p = {REMOTE_ACTIVE_LOCK!r}\n"
            f"os.makedirs(os.path.dirname(p), exist_ok=True)\n"
            f"tmp = p + '.tmp'\n"
            f"with open(tmp, 'w', encoding='utf-8') as f:\n"
            f"    f.write({payload!r})\n"
            f"os.replace(tmp, p)\n"
            f"print('LOCK_OK')\n"
        )
        res = self.exec_py(code, timeout=20, retries=2)
        return res.returncode == 0 and "LOCK_OK" in res.stdout

    def clear_active_job_lock(self) -> None:
        """Remove any stale active_job.lock before arming a warmup idle watchdog."""
        code = (
            f"import os\n"
            f"for p in ({REMOTE_ACTIVE_LOCK!r}, {REMOTE_WATCHDOG_STATUS!r}):\n"
            f"    try:\n"
            f"        os.remove(p)\n"
            f"    except FileNotFoundError:\n"
            f"        pass\n"
        )
        self.exec_py(code, timeout=20, retries=2)

    def write_remote_flag(self, remote_p: str, payload: dict | None = None) -> None:
        """Atomically write a small remote flag/marker file via exec_py."""
        body = json.dumps(payload if payload is not None else {"ts": time.time()}, ensure_ascii=False)
        code = (
            f"import os\n"
            f"p = {remote_p!r}\n"
            f"d = os.path.dirname(p)\n"
            f"if d: os.makedirs(d, exist_ok=True)\n"
            f"tmp = p + '.tmp'\n"
            f"with open(tmp, 'w', encoding='utf-8') as f:\n"
            f"    f.write({body!r})\n"
            f"os.replace(tmp, p)\n"
            f"print('FLAG_OK')\n"
        )
        res = self.exec_py(code, timeout=25, retries=3)
        if res.returncode != 0 or "FLAG_OK" not in res.stdout:
            raise RuntimeError(f"Failed writing remote flag {remote_p}: {res.stdout} {res.stderr}")

    def prepare_run_workspace(
        self,
        status_remote: str,
        job_keys: list[str],
        *,
        force_clean_outputs: bool = False,
    ) -> None:
        """Reset per-run control files & ready markers while preserving warm bootstrap/model cache."""
        code = (
            f"import glob, os\n"
            f"os.makedirs('/content/work/in', exist_ok=True)\n"
            f"os.makedirs('/content/work/out', exist_ok=True)\n"
            f"for p in ({REMOTE_UPLOAD_DONE!r}, {REMOTE_UPLOAD_ABORT!r}, {status_remote!r}):\n"
            f"    try:\n"
            f"        os.remove(p)\n"
            f"    except FileNotFoundError:\n"
            f"        pass\n"
            f"for key in {job_keys!r}:\n"
            f"    for rp in glob.glob(os.path.join('/content/work/in', f'{{key}}*.ready')):\n"
            f"        try:\n"
            f"            os.remove(rp)\n"
            f"        except OSError:\n"
            f"            pass\n"
            f"    if {bool(force_clean_outputs)!r}:\n"
            f"        for op in glob.glob(os.path.join('/content/work/out', f'{{key}}_*')):\n"
            f"            try:\n"
            f"                os.remove(op)\n"
            f"            except OSError:\n"
            f"                pass\n"
            f"print('WS_READY')\n"
        )
        res = self.exec_py(code, timeout=30, retries=2)
        if res.returncode != 0 or "WS_READY" not in res.stdout:
            raise RuntimeError(f"Failed preparing remote workspace: {res.stdout} {res.stderr}")

    def check_bootstrap_status(
        self,
        status_remote: str = REMOTE_BOOTSTRAP_STATUS,
        pid_remote: str = REMOTE_BOOTSTRAP_PID,
    ) -> dict:
        """Inspect remote bootstrap_ready.json and whether bootstrap PID is still running."""
        code = (
            f"import json, os\n"
            f"data = None\n"
            f"if os.path.exists({status_remote!r}):\n"
            f"    try:\n"
            f"        with open({status_remote!r}, 'r', encoding='utf-8') as f:\n"
            f"            data = json.load(f)\n"
            f"    except Exception:\n"
            f"        data = None\n"
            f"pid, alive = None, False\n"
            f"if os.path.exists({pid_remote!r}):\n"
            f"    try:\n"
            f"        pid = int(open({pid_remote!r}, encoding='utf-8').read().strip())\n"
            f"        if pid > 0 and os.path.exists(f'/proc/{{pid}}'):\n"
            f"            raw = open(f'/proc/{{pid}}/stat', encoding='utf-8', errors='replace').read()\n"
            f"            alive = raw.rsplit(')', 1)[1].split()[0] != 'Z'\n"
            f"    except Exception:\n"
            f"        pid, alive = None, False\n"
            f"print('BOOT_JSON', json.dumps({{'state': (data or {{}}).get('state'), 'alive': alive, 'pid': pid, 'data': data}}, ensure_ascii=False))\n"
        )
        res = self.exec_py(code, timeout=25, retries=2)
        m = re.search(r"BOOT_JSON (\{.*\})", res.stdout)
        if res.returncode != 0 or not m:
            return {"state": None, "alive": False, "pid": None, "data": None}
        return json.loads(m.group(1))

    def ensure_remote_bootstrap(
        self,
        *,
        model: str,
        overlap: int,
        whisper_model: str | None,
        include_whisper: bool,
    ) -> tuple[int | None, bool]:
        """Start REMOTE_BOOTSTRAP_WORKER in background unless already ready/running for matching models.

        Returns ``(bootstrap_pid, already_ready)``.
        """
        st = self.check_bootstrap_status()
        bdata = st.get("data") or {}
        models_match = (
            bdata.get("model") == model
            and (not include_whisper or (bool(bdata.get("include_whisper")) and bdata.get("whisper_model") == whisper_model))
        )
        if st.get("state") == "ready" and models_match:
            print("[colab-async] Remote bootstrap already READY (reusing warm environment & cached models).", flush=True)
            return None, True
        if st.get("state") == "running" and st.get("alive") and models_match and isinstance(st.get("pid"), int):
            print(f"[colab-async] Attaching to in-progress remote bootstrap PID={st['pid']}.", flush=True)
            return int(st["pid"]), False

        boot_cfg = self.scratch_dir / "bootstrap_cfg.json"
        boot_script = self.scratch_dir / "bootstrap_worker.py"
        atomic_write_json(boot_cfg, {
            "status_file": REMOTE_BOOTSTRAP_STATUS,
            "tmp_dir": "/content/work/tmp",
            "model": model,
            "overlap": int(overlap),
            "include_whisper": bool(include_whisper),
            "whisper_model": whisper_model if include_whisper else None,
        })
        boot_script.write_text(REMOTE_BOOTSTRAP_WORKER, encoding="utf-8")
        self.upload_file(boot_cfg, "/content/work/bootstrap_cfg.json")
        self.upload_file(boot_script, "/content/work/bootstrap_worker.py")
        boot_pid = self.launch_background(
            ["python3", "-u", "/content/work/bootstrap_worker.py", "/content/work/bootstrap_cfg.json"],
            REMOTE_BOOTSTRAP_STATUS,
            REMOTE_BOOTSTRAP_LOG,
            pid_remote=REMOTE_BOOTSTRAP_PID,
        )
        print(f"[colab-async] Launched background remote bootstrap PID={boot_pid}.", flush=True)
        return boot_pid, False

    def launch_idle_watchdog(self, idle_timeout_sec: float, bootstrap_pid: int | None = None) -> int:
        """Launch REMOTE_IDLE_WATCHDOG alongside warmup bootstrap."""
        wd_cfg = self.scratch_dir / "watchdog_cfg.json"
        wd_script = self.scratch_dir / "idle_watchdog.py"
        atomic_write_json(wd_cfg, {
            "timeout_sec": float(idle_timeout_sec),
            "lock_file": REMOTE_ACTIVE_LOCK,
            "status_file": REMOTE_WATCHDOG_STATUS,
            "bootstrap_pid": bootstrap_pid,
            "poll_sec": 2.0,
        })
        wd_script.write_text(REMOTE_IDLE_WATCHDOG, encoding="utf-8")
        self.upload_file(wd_cfg, "/content/work/watchdog_cfg.json")
        self.upload_file(wd_script, "/content/work/idle_watchdog.py")
        wd_pid = self.launch_background(
            ["python3", "-u", "/content/work/idle_watchdog.py", "/content/work/watchdog_cfg.json"],
            REMOTE_WATCHDOG_STATUS,
            REMOTE_WATCHDOG_LOG,
            pid_remote=REMOTE_WATCHDOG_PID,
        )
        print(f"[colab-async] Armed remote idle watchdog PID={wd_pid} (timeout={idle_timeout_sec:.0f}s).", flush=True)
        return wd_pid

    def stop(self, timeout: float = 30.0) -> None:
        if self._stopped:
            return
        self._stopped = True
        self.cli("stop", "-s", self.session, timeout=max(5.0, float(timeout)))

    def check_orphan_assignments(self) -> None:
        """Guard against google-colab-cli #263 orphan GPU assignments billing CU after timeout/stop."""
        res = self.cli("usage", timeout=20)
        if res.returncode != 0:
            return
        m = re.search(r"Active assignments:\s*(\d+)", res.stdout)
        if m and int(m.group(1)) > 0:
            print(
                f"[colab-async] WARNING (google-colab-cli #263): {m.group(1)} active Colab assignment(s) remain! "
                "Check `colab ls` / Colab Runtime Manager to stop any unregistered orphan VM.",
                file=sys.stderr, flush=True,
            )

    def _cli_with_retry(self, *args: str, timeout: float = 180.0, max_retries: int = 3) -> subprocess.CompletedProcess[str]:
        last = subprocess.CompletedProcess([], 1, "", "not attempted")
        for attempt in range(max(1, max_retries)):
            last = self.cli(*args, timeout=timeout)
            if last.returncode == 0:
                return last
            out = last.stdout + "\n" + last.stderr
            if AUTH_ERR_RE.search(out):
                break
            if attempt + 1 < max_retries:
                backoff = 2.0 * (attempt + 1)
                print(f"[colab-async] Transient CLI error ({args[0]} attempt {attempt+1}/{max_retries}), retrying in {backoff:.0f}s...", flush=True)
                time.sleep(backoff)
        return last

    def upload_file(self, local_p: Path, remote_p: str, ready_marker: str | None = None) -> None:
        rel = remote_p.lstrip("/")
        local_sha = _sha256_file(local_p)
        ready_block = ""
        if ready_marker:
            ready_block = (
                f"rm = {ready_marker!r}\n"
                f"rd = os.path.dirname(rm)\n"
                f"if rd: os.makedirs(rd, exist_ok=True)\n"
                f"rtmp = rm + '.tmp'\n"
                f"with open(rtmp, 'w', encoding='utf-8') as rf:\n"
                f"    rf.write('ok')\n"
                f"os.replace(rtmp, rm)\n"
            )
        if local_p.stat().st_size <= CHUNK_BYTES:
            mk = self.exec_py(f"import os; d=os.path.dirname({remote_p!r}); d and os.makedirs(d, exist_ok=True)")
            if mk.returncode != 0:
                raise RuntimeError(f"remote mkdir failed for {remote_p}: {mk.stdout} {mk.stderr}")
            res = self._cli_with_retry("upload", "-s", self.session, str(local_p), rel, timeout=180, max_retries=3)
            if res.returncode != 0:
                raise RuntimeError(f"upload failed {local_p}: {res.stdout} {res.stderr}")
            verify_py = (
                f"import hashlib, os\n"
                f"h = hashlib.sha256()\n"
                f"with open({remote_p!r}, 'rb') as f:\n"
                f"    while b := f.read(1 << 20):\n"
                f"        h.update(b)\n"
                f"assert h.hexdigest() == {local_sha!r}, f'sha256 mismatch: {{h.hexdigest()}}'\n"
                f"{ready_block}"
                f"print('UPLOAD_VERIFIED', h.hexdigest()[:12])\n"
            )
            chk = self.exec_py(verify_py, timeout=45)
            if chk.returncode != 0 or "UPLOAD_VERIFIED" not in chk.stdout:
                raise RuntimeError(f"remote upload verify failed for {remote_p}: {chk.stdout} {chk.stderr}")
            return

        tag = hashlib.sha256(f"{self.session}:{remote_p}".encode("utf-8")).hexdigest()[:16]
        parts_dir = f"/content/work/_up_{tag}"
        mk = self.exec_py(
            f"import os, shutil\n"
            f"pdir = {parts_dir!r}\n"
            f"shutil.rmtree(pdir, ignore_errors=True)\n"
            f"os.makedirs(pdir, exist_ok=True)\n"
            f"d = os.path.dirname({remote_p!r})\n"
            f"if d: os.makedirs(d, exist_ok=True)\n"
        )
        if mk.returncode != 0:
            raise RuntimeError(f"remote upload prep failed for {remote_p}: {mk.stdout} {mk.stderr}")
        total_parts = (local_p.stat().st_size + CHUNK_BYTES - 1) // CHUNK_BYTES
        try:
            with local_p.open("rb") as f:
                idx = 0
                while chunk := f.read(CHUNK_BYTES):
                    part_loc = self.scratch_dir / f"up_{tag}_{idx:04d}.part"
                    try:
                        part_loc.write_bytes(chunk)
                        res = self._cli_with_retry(
                            "upload", "-s", self.session, str(part_loc), f"{parts_dir.lstrip('/')}/p{idx:04d}",
                            timeout=180, max_retries=3,
                        )
                    finally:
                        part_loc.unlink(missing_ok=True)
                    if res.returncode != 0:
                        raise RuntimeError(f"chunk upload {idx} failed: {res.stdout} {res.stderr}")
                    idx += 1
                    print(f"[colab-async]   upload chunk {idx}/{total_parts}", flush=True)
            merge_py = (
                f"import glob, hashlib, os, shutil\n"
                f"pdir = {parts_dir!r}\n"
                f"h = hashlib.sha256()\n"
                f"with open({remote_p!r}, 'wb') as out:\n"
                f"    for p in sorted(glob.glob(os.path.join(pdir, 'p*'))):\n"
                f"        with open(p, 'rb') as pf:\n"
                f"            b = pf.read()\n"
                f"        h.update(b)\n"
                f"        out.write(b)\n"
                f"shutil.rmtree(pdir, ignore_errors=True)\n"
                f"assert h.hexdigest() == {local_sha!r}, 'sha256 mismatch'\n"
                f"{ready_block}"
                f"print('UPLOAD_VERIFIED', h.hexdigest()[:12])\n"
            )
            chk = self.exec_py(merge_py, timeout=90)
            if chk.returncode != 0 or "UPLOAD_VERIFIED" not in chk.stdout:
                raise RuntimeError(f"remote merge failed: {chk.stdout} {chk.stderr}")
        except BaseException:
            self.exec_py(f"import shutil; shutil.rmtree({parts_dir!r}, ignore_errors=True)", timeout=30, retries=1)
            raise

    def download_file(self, remote_p: str, local_p: Path, max_retries: int = 3) -> None:
        local_p.parent.mkdir(parents=True, exist_ok=True)
        meta = self.exec_py(
            f"import hashlib, json, os\n"
            f"p = {remote_p!r}\n"
            f"h = hashlib.sha256()\n"
            f"with open(p, 'rb') as f:\n"
            f"    while b := f.read(1 << 20):\n"
            f"        h.update(b)\n"
            f"print('DL_META', json.dumps({{'size': os.path.getsize(p), 'sha256': h.hexdigest()}}))\n",
            timeout=45, retries=3,
        )
        m = re.search(r"DL_META (\{.*\})", meta.stdout)
        if meta.returncode != 0 or not m:
            raise RuntimeError(f"remote stat failed for {remote_p}: {meta.stdout} {meta.stderr}")
        info = json.loads(m.group(1))
        tag = hashlib.sha256(f"{self.session}:{remote_p}".encode("utf-8")).hexdigest()[:16]
        tmp_dst = local_p.parent / f".{local_p.name}.{os.getpid()}.{tag}.tmp"
        pdir: str | None = None
        part_files: list[Path] = []
        try:
            if info["size"] <= CHUNK_BYTES:
                res = self._cli_with_retry(
                    "download", "-s", self.session, remote_p.lstrip("/"), str(tmp_dst),
                    timeout=180, max_retries=max_retries,
                )
                if res.returncode != 0:
                    raise RuntimeError(f"download failed: {res.stdout} {res.stderr}")
            else:
                pdir = f"/content/work/_dl_{tag}"
                split_py = (
                    f"import os, shutil\n"
                    f"pdir = {pdir!r}\n"
                    f"shutil.rmtree(pdir, ignore_errors=True)\n"
                    f"os.makedirs(pdir, exist_ok=True)\n"
                    f"with open({remote_p!r}, 'rb') as f:\n"
                    f"    i = 0\n"
                    f"    while b := f.read({CHUNK_BYTES}):\n"
                    f"        with open(os.path.join(pdir, f'p{{i:04d}}'), 'wb') as pf:\n"
                    f"            pf.write(b)\n"
                    f"        i += 1\n"
                    f"print('DL_PARTS', i)\n"
                )
                sp = self.exec_py(split_py, timeout=120)
                pm = re.search(r"DL_PARTS (\d+)", sp.stdout)
                if sp.returncode != 0 or not pm:
                    raise RuntimeError(f"remote split failed: {sp.stdout} {sp.stderr}")
                n_parts = int(pm.group(1))
                with tmp_dst.open("wb") as out:
                    for i in range(n_parts):
                        pl = self.scratch_dir / f"dl_{tag}_{i:04d}.part"
                        part_files.append(pl)
                        res = self._cli_with_retry(
                            "download", "-s", self.session, f"{pdir.lstrip('/')}/p{i:04d}", str(pl),
                            timeout=180, max_retries=max_retries,
                        )
                        if res.returncode != 0:
                            raise RuntimeError(f"download part {i}/{n_parts} failed: {res.stdout} {res.stderr}")
                        out.write(pl.read_bytes())
                        pl.unlink(missing_ok=True)
                        if (i + 1) % 5 == 0 or i + 1 == n_parts:
                            print(f"[colab-async]   download chunk {i+1}/{n_parts}", flush=True)
            if _sha256_file(tmp_dst) != info["sha256"]:
                raise RuntimeError(f"download sha256 mismatch for {remote_p}")
            os.replace(tmp_dst, local_p)
        finally:
            tmp_dst.unlink(missing_ok=True)
            for pl in part_files:
                try:
                    pl.unlink(missing_ok=True)
                except OSError:
                    pass
            if pdir is not None:
                self.exec_py(f"import shutil; shutil.rmtree({pdir!r}, ignore_errors=True)", timeout=30, retries=1)

    def _drain_log_and_status(self, status_remote: str, log_remote: str, log_offset: int) -> tuple[dict | None, int]:
        """Drain remaining remote log bytes and re-read terminal status after process exit."""
        final_status: dict | None = None
        for _ in range(16):
            drain_py = (
                f"import json, os\n"
                f"status = None\n"
                f"if os.path.exists({status_remote!r}):\n"
                f"    try:\n"
                f"        with open({status_remote!r}, 'r', encoding='utf-8') as sf:\n"
                f"            status = json.load(sf)\n"
                f"    except Exception:\n"
                f"        status = None\n"
                f"chunk, new_off = '', {log_offset}\n"
                f"if os.path.exists({log_remote!r}):\n"
                f"    with open({log_remote!r}, 'r', encoding='utf-8', errors='replace') as lf:\n"
                f"        lf.seek({log_offset})\n"
                f"        chunk = lf.read(65536)\n"
                f"        new_off = lf.tell()\n"
                f"print('DRAIN_JSON', json.dumps({{'status': status, 'log': chunk, 'off': new_off}}, ensure_ascii=False))\n"
            )
            pr = self.exec_py(drain_py, timeout=30, retries=2)
            dm = re.search(r"DRAIN_JSON (\{.*\})", pr.stdout)
            if pr.returncode != 0 or not dm:
                break
            d = json.loads(dm.group(1))
            if d["status"] is not None:
                final_status = d["status"]
            if d["log"]:
                sys.stdout.write(d["log"])
                sys.stdout.flush()
            if d["off"] <= log_offset or len(d["log"]) < 65536:
                log_offset = d["off"]
                break
            log_offset = d["off"]
        return final_status, log_offset

    def launch_background(
        self,
        cmd_list: list[str],
        status_remote: str,
        log_remote: str,
        *,
        pid_remote: str = "/content/work/job.pid",
    ) -> int:
        launcher = (
            f"import os, subprocess\n"
            f"for p in ({status_remote!r}, {log_remote!r}, {pid_remote!r}):\n"
            f"    d = os.path.dirname(p)\n"
            f"    if d: os.makedirs(d, exist_ok=True)\n"
            f"with open({log_remote!r}, 'w', encoding='utf-8') as log_f:\n"
            f"    p = subprocess.Popen({cmd_list!r}, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)\n"
            f"with open({pid_remote!r}, 'w', encoding='utf-8') as pf:\n"
            f"    pf.write(str(p.pid))\n"
            f"print('LAUNCHED_PID', p.pid)\n"
        )
        res = self.exec_py(launcher, timeout=30)
        m = re.search(r"LAUNCHED_PID (\d+)", res.stdout)
        if res.returncode != 0 or not m:
            raise RuntimeError(f"nohup launch failed: {res.stdout} {res.stderr}")
        return int(m.group(1))

    def poll_remote_job(
        self,
        pid: int,
        status_remote: str,
        log_remote: str,
        poll_sec: float,
        max_job_sec: float,
        on_poll=None,
        max_poll_misses: int = 6,
        *,
        terminal_states: tuple[str, ...] = ("done", "failed"),
        initial_delay: float | None = None,
    ) -> dict:
        print(f"[colab-async] Polling remote PID={pid} every {poll_sec:.0f}s (max {max_job_sec:.0f}s)", flush=True)
        deadline = time.monotonic() + max_job_sec
        log_offset = 0
        consec_misses = 0
        first_poll = True
        while time.monotonic() < deadline:
            sleep_s = (poll_sec if initial_delay is None else initial_delay) if first_poll else poll_sec
            first_poll = False
            if sleep_s > 0:
                time.sleep(sleep_s)
            probe = (
                f"import json, os\n"
                f"alive = os.path.exists('/proc/{pid}')\n"
                f"if alive:\n"
                f"    try:\n"
                f"        with open('/proc/{pid}/stat', 'r', encoding='utf-8', errors='replace') as psf:\n"
                f"            raw_stat = psf.read()\n"
                f"        st_char = raw_stat.rsplit(')', 1)[1].split()[0]\n"
                f"        if st_char == 'Z':\n"
                f"            alive = False\n"
                f"    except Exception:\n"
                f"        alive = False\n"
                f"status = None\n"
                f"if os.path.exists({status_remote!r}):\n"
                f"    try:\n"
                f"        with open({status_remote!r}, 'r', encoding='utf-8') as sf:\n"
                f"            status = json.load(sf)\n"
                f"    except Exception:\n"
                f"        status = None\n"
                f"log_chunk, new_off = '', {log_offset}\n"
                f"if os.path.exists({log_remote!r}):\n"
                f"    with open({log_remote!r}, 'r', encoding='utf-8', errors='replace') as lf:\n"
                f"        lf.seek({log_offset})\n"
                f"        log_chunk = lf.read(16384)\n"
                f"        new_off = lf.tell()\n"
                f"print('POLL_JSON', json.dumps({{'alive': alive, 'status': status, 'log': log_chunk, 'off': new_off}}, ensure_ascii=False))\n"
            )
            pr = self.exec_py(probe, timeout=30, retries=3)
            pm = re.search(r"POLL_JSON (\{.*\})", pr.stdout)
            if not pm:
                consec_misses += 1
                print(f"[colab-async] Transient poll miss {consec_misses}/{max_poll_misses}: {(pr.stderr or pr.stdout).strip()[:160]}", flush=True)
                if consec_misses >= max_poll_misses:
                    raise RuntimeError(f"Remote session lost after {consec_misses} consecutive poll misses")
                continue
            consec_misses = 0
            data = json.loads(pm.group(1))
            log_offset = data["off"]
            if data["log"]:
                sys.stdout.write(data["log"]); sys.stdout.flush()
            if on_poll and data["status"]:
                try:
                    on_poll(data["status"])
                except Exception as exc:
                    print(f"[colab-async] WARN: transient on_poll error (will retry next poll): {exc}", flush=True)
            st = (data["status"] or {}).get("state")
            if st in terminal_states or not data["alive"]:
                drained_status, log_offset = self._drain_log_and_status(status_remote, log_remote, log_offset)
                final_st = drained_status if drained_status is not None else data["status"]
                if final_st is None:
                    return {"state": "failed", "exit_code": 1, "error": "process died without status"}
                if (not data["alive"]) and final_st.get("state") not in terminal_states:
                    return {
                        **final_st,
                        "state": "failed",
                        "exit_code": 1,
                        "error": final_st.get("error") or "process died without terminal status",
                    }
                return final_st
        raise TimeoutError(f"Remote job exceeded --max-job-sec {max_job_sec:.0f}s")

    def launch_and_poll(
        self,
        cmd_list: list[str],
        status_remote: str,
        log_remote: str,
        poll_sec: float,
        max_job_sec: float,
        on_poll=None,
        max_poll_misses: int = 6,
    ) -> dict:
        pid = self.launch_background(cmd_list, status_remote, log_remote)
        print(f"[colab-async] Launched remote PID={pid} | polling every {poll_sec:.0f}s (max {max_job_sec:.0f}s)", flush=True)
        return self.poll_remote_job(
            pid,
            status_remote,
            log_remote,
            poll_sec,
            max_job_sec,
            on_poll=on_poll,
            max_poll_misses=max_poll_misses,
            initial_delay=poll_sec,
        )


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """Terminate a child process and its entire descendant tree (Windows-safe)."""
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        try:
            run_subprocess_utf8(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                capture_output=True, text=True, timeout=15,
            )
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass
    else:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass


def run_local_sep_fallback(
    args: argparse.Namespace,
    chapters: list[str] | None = None,
    vocals_dir: Path | None = None,
    *,
    proj_dir: Path | None = None,
) -> int:
    target_proj = proj_dir or args.proj_dir
    if not target_proj or not ROCM_PYTHON.exists() or not LOCAL_SEP_SCRIPT.exists():
        print("[colab-async] Fallback unavailable (missing --proj-dir, venv_rocm, or separate_vocals_dml.py).", file=sys.stderr)
        return CIRCUIT_BREAKER_EXIT
    ch_csv = ",".join(chapters) if chapters else args.chapters
    out_dir = vocals_dir or args.vocals_dir or (target_proj.resolve() / "audio" / "vocals_16k")
    cmd = [
        str(ROCM_PYTHON), str(LOCAL_SEP_SCRIPT),
        "--proj-dir", str(target_proj), "--tier", "surgical",
        "--out-dir", str(out_dir),
    ]
    if ch_csv:
        cmd += ["--chapters", ch_csv]
    if args.force:
        cmd.append("--force")
    print(f"[colab-async] Invoking local 780M ROCm fallback ({target_proj.name}): {' '.join(cmd)}", flush=True)
    return run_subprocess_utf8(cmd).returncode


def run_local_songpack_fallback(
    args: argparse.Namespace,
    remaining: list[str],
    raw_chapters: set[str],
    vocals_dir: Path,
    asr_dir: Path,
    *,
    proj_dir: Path | None = None,
) -> int:
    if not remaining:
        return 0
    target_proj = proj_dir or args.proj_dir
    if not target_proj or not ROCM_PYTHON.exists() or not ASR_PYTHON.exists():
        print("[colab-async] Local song-pack fallback unavailable (missing --proj-dir, venv_rocm, or venv).", file=sys.stderr)
        return CIRCUIT_BREAKER_EXIT
    for sc in (LOCAL_SEP_SCRIPT, LOCAL_ASR_SCRIPT, LOCAL_GAP_SCRIPT):
        if not sc.exists():
            print(f"[colab-async] Missing local fallback script: {sc}", file=sys.stderr)
            return CIRCUIT_BREAKER_EXIT

    # Under --force, remove stale target vocals/ASR BEFORE launching p_sep + p_asr concurrently
    # so run_asr_batch.py cannot race ahead and consume pre-existing stale vocals WAVs.
    if args.force:
        for ch in remaining:
            for stale in (
                vocals_dir / f"{ch}_vocals.wav",
                asr_dir / f"{ch}_asr.json",
                *([asr_dir / f"{ch}_raw_asr.json"] if ch in raw_chapters else []),
            ):
                try:
                    stale.unlink(missing_ok=True)
                except OSError:
                    pass

    ch_csv = ",".join(remaining)
    rem_raw = [c for c in remaining if c in raw_chapters and (args.force or not (asr_dir / f"{c}_raw_asr.json").exists())]
    sep_cmd = [
        str(ROCM_PYTHON), str(LOCAL_SEP_SCRIPT),
        "--proj-dir", str(target_proj), "--tier", "fast",
        "--out-dir", str(vocals_dir), "--chapters", ch_csv,
    ]
    asr_cmd = [
        str(ASR_PYTHON), str(LOCAL_ASR_SCRIPT),
        "--proj-dir", str(target_proj),
        "--vocals-dir", str(vocals_dir), "--out-dir", str(asr_dir),
        "--chapters", ch_csv, "--workers", "2", "--cpu-threads", "4", "--max-wait-sec", "1800",
    ]
    if rem_raw:
        asr_cmd += ["--raw-chapters", ",".join(rem_raw)]
    if args.force:
        sep_cmd.append("--force")
        asr_cmd.append("--force")

    print(f"[colab-async] Invoking local full fallback for {target_proj.name} ({len(remaining)} chapter(s)): {ch_csv}", flush=True)
    print(f"[colab-async]   780M ROCm fast: {' '.join(sep_cmd)}", flush=True)
    print(f"[colab-async]   CPU 2x4T ASR  : {' '.join(asr_cmd)}", flush=True)

    p_sep = subprocess.Popen(sep_cmd)
    p_asr = subprocess.Popen(asr_cmd)
    try:
        rc_sep = p_sep.wait()
        if rc_sep != 0:
            _kill_process_tree(p_asr)
            print(f"[colab-async] Local ROCm separation failed (rc={rc_sep})", file=sys.stderr)
            return rc_sep
        rc_asr = p_asr.wait()
        if rc_asr != 0:
            print(f"[colab-async] Local CPU ASR failed (rc={rc_asr})", file=sys.stderr)
            return rc_asr
    except BaseException:
        _kill_process_tree(p_sep)
        _kill_process_tree(p_asr)
        raise

    gap_cmd = [
        str(ASR_PYTHON), str(LOCAL_GAP_SCRIPT),
        "--proj-dir", str(target_proj),
        "--vocals-dir", str(vocals_dir), "--asr-dir", str(asr_dir),
        "--chapters", ch_csv,
    ]
    if args.force:
        gap_cmd.append("--force")
    print(f"[colab-async]   Stage 1.5 gap : {' '.join(gap_cmd)}", flush=True)
    return run_subprocess_utf8(gap_cmd).returncode


def run_multi_project_fallback(args: argparse.Namespace, remaining_specs: list[dict], task: str) -> int:
    """Invoke local fallback per project for any unlanded chapters across 1 or more projects."""
    if not remaining_specs:
        return 0
    grouped: dict[int, list[dict]] = {}
    for spec in remaining_specs:
        grouped.setdefault(int(spec["proj_idx"]), []).append(spec)
    worst_rc = 0
    for proj_idx in sorted(grouped):
        items = grouped[proj_idx]
        p_dir = items[0]["proj_dir"]
        p_vocals = items[0]["vocals_dir"]
        p_asr = items[0]["asr_dir"]
        p_chapters = [it["chapter"] for it in items]
        p_raw = {it["chapter"] for it in items if it.get("do_raw")}
        if task == "song-pack":
            rc = run_local_songpack_fallback(args, p_chapters, p_raw, p_vocals, p_asr, proj_dir=p_dir)
        else:
            rc = run_local_sep_fallback(args, p_chapters, vocals_dir=p_vocals, proj_dir=p_dir)
        if rc != 0 and worst_rc == 0:
            worst_rc = rc
    return worst_rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Async Colab Pro runner over colab-cli v0.8.0 (L4->A100 chain, warmup/reuse, streaming overlap & multi-project batching).")
    ap.add_argument("--task", choices=("song-pack", "separate", "script", "warmup"), required=True)
    ap.add_argument("--gpu-chain", default=None, help="Ordered GPU failover chain (default: L4,A100; e.g. A100,L4)")
    ap.add_argument("--gpu", default=None, help="Single GPU override (legacy compat; ignored if --gpu-chain is set)")
    ap.add_argument("--high-mem", action="store_true")
    ap.add_argument("--session", default=None)
    ap.add_argument("--reuse-session", action="store_true", help="Reuse existing --session (or work_dir/warm_session.json) by pinging before falling back to provision_chain()")
    ap.add_argument("--idle-timeout-sec", type=float, default=600.0, help="warmup: remote idle watchdog timeout in seconds before expiring without active_job.lock (default 600s)")
    ap.add_argument("--wait-ready", action="store_true", help="warmup: block until remote bootstrap finishes instead of returning immediately after background launch")
    ap.add_argument("--colab-home", type=Path, default=DEFAULT_COLAB_HOME, help="Stable OAuth/session home dir for colab-cli (independent of --work-dir)")
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR, help="Scratch root for per-session temp chunks/configs")
    ap.add_argument("--colab-exe", type=Path, default=COLAB_EXE)
    ap.add_argument("--timeout-provision-sec", type=float, default=180.0, help="Total circuit-breaker budget across GPU chain (default 180s -> exit 42)")
    ap.add_argument("--poll-interval-sec", type=float, default=15.0)
    ap.add_argument("--max-job-sec", type=float, default=7200.0)
    ap.add_argument("--keep-session", action="store_true")
    ap.add_argument("--auto-fallback", action="store_true", help="On circuit break (exit 42) or mid-run disconnect, finish remaining chapters locally")
    # --task song-pack & separate options
    ap.add_argument("--proj-dir", type=Path, default=None, help="Single concert project directory")
    ap.add_argument("--proj-dirs", nargs="+", type=Path, default=None, help="One or more concert project directories to batch in a single Colab session")
    ap.add_argument("--chapters", type=str, default=None, help="Comma-separated song chapter IDs (default: all songs in manifest)")
    ap.add_argument("--raw-chapters", type=str, default=None, help="song-pack: optional comma-separated chapters for raw-audio ASR supplement")
    ap.add_argument("--vocals-dir", type=Path, default=None, help="Single-project override; defaults to <proj>/audio/vocals_16k")
    ap.add_argument("--asr-dir", type=Path, default=None, help="Single-project override; defaults to <proj>/align/asr")
    ap.add_argument("--model", default="mel_band_roformer_kim_ft2_bleedless_unwa.ckpt")
    ap.add_argument("--overlap", type=int, default=2, help="MelBand-RoFormer overlap (default: 2)")
    ap.add_argument("--whisper-model", default="large-v3-turbo")
    ap.add_argument("--upload-workers", type=int, default=4, help="Parallel local ffmpeg threads for 16-bit 44.1kHz FLAC pre-encoding")
    ap.add_argument("--force", action="store_true", help="Re-process chapters even if already landed locally")
    ap.add_argument("--drive-out-dir", type=str, default=None, help="Optional remote /content/drive/MyDrive/... atomic landing mirror")
    # --task script options
    ap.add_argument("--script", type=Path, default=None)
    ap.add_argument("--upload", action="append", default=[], help="local_path:remote_path (repeatable)")
    ap.add_argument("--download", action="append", default=[], help="remote_path:local_path (repeatable)")
    ap.add_argument("--script-args", nargs=argparse.REMAINDER, default=[], help="Args forwarded to --script (place last)")
    args = ap.parse_args(argv)

    proj_dirs = resolve_project_dirs(args.proj_dir, args.proj_dirs)
    setup_d_drive_env(proj_dirs[0] if proj_dirs else None)
    gpu_chain = resolve_gpu_chain(args.gpu, args.gpu_chain)
    work_dir_res = args.work_dir.resolve()

    # Pre-check pending chapters across ALL projects BEFORE provisioning a paid GPU session!
    pending_specs: list[dict] = []
    if args.task in ("separate", "song-pack"):
        if not proj_dirs:
            ap.error(f"--proj-dir or --proj-dirs is required for --task {args.task}")
        if len(proj_dirs) > 1 and (args.vocals_dir is not None or args.asr_dir is not None):
            ap.error("--vocals-dir / --asr-dir overrides are only supported for a single project; omit them with multiple --proj-dirs")
        if args.task == "song-pack" and not LOCAL_GAP_SCRIPT.exists():
            raise FileNotFoundError(f"Missing shared Stage 1.5 script: {LOCAL_GAP_SCRIPT}")
        pending_specs, total_targets = collect_project_jobs(
            proj_dirs,
            args.task,
            chapters_arg=args.chapters,
            raw_chapters_arg=args.raw_chapters,
            force=args.force,
            vocals_dir_override=args.vocals_dir,
            asr_dir_override=args.asr_dir,
        )
        if total_targets == 0:
            raise SystemExit("No target chapters found; pass --chapters ch02,ch03 or provide manifest.json with song chapters.")
        if not pending_specs:
            print(
                f"[colab-async] All {total_targets} requested chapter(s) across {len(proj_dirs)} project(s) "
                "already landed locally (0 CU used).",
                flush=True,
            )
            return 0

    session = args.session
    if not session and args.reuse_session:
        warm_meta_p = work_dir_res / "warm_session.json"
        if warm_meta_p.exists():
            try:
                warm_meta = read_json(warm_meta_p)
                if isinstance(warm_meta, dict) and warm_meta.get("session"):
                    session = str(warm_meta["session"])
                    print(f"[colab-async] Loaded warm session from {warm_meta_p}: {session}", flush=True)
            except Exception:
                pass
    if not session:
        prefix = "lcs-warm" if args.task == "warmup" else f"lcs-{args.task}"
        session = f"{prefix}-{int(time.time()) % 100000}-{os.getpid() % 1000}"

    runner = ColabRunner(args.colab_exe, work_dir_res, session, colab_home=args.colab_home)
    ok, msg, chosen_gpu, was_reused = runner.acquire_session(
        gpu_chain,
        args.high_mem,
        args.timeout_provision_sec,
        reuse_session=args.reuse_session,
    )
    if not ok:
        print(f"[colab-async] CIRCUIT BREAKER TRIPPED (exit {CIRCUIT_BREAKER_EXIT}): {msg}", file=sys.stderr, flush=True)
        runner.check_orphan_assignments()
        shutil.rmtree(runner.scratch_dir, ignore_errors=True)
        if args.auto_fallback and args.task in ("song-pack", "separate"):
            return run_multi_project_fallback(args, pending_specs, args.task)
        return CIRCUIT_BREAKER_EXIT
    if was_reused:
        print(f"[colab-async] Reusing active warm session {session}.", flush=True)
    else:
        print(f"[colab-async] Provisioned session {session} on {chosen_gpu}.", flush=True)

    landed: set[str] = set()
    keep_warm_session = False
    try:
        if args.task == "warmup":
            runner.clear_active_job_lock()
            boot_pid, boot_already_ready = runner.ensure_remote_bootstrap(
                model=args.model,
                overlap=args.overlap,
                whisper_model=args.whisper_model,
                include_whisper=True,
            )
            wd_pid = runner.launch_idle_watchdog(args.idle_timeout_sec, bootstrap_pid=boot_pid)
            warm_meta = {
                "session": session,
                "gpu": chosen_gpu,
                "model": args.model,
                "overlap": args.overlap,
                "whisper_model": args.whisper_model,
                "idle_timeout_sec": float(args.idle_timeout_sec),
                "bootstrap_pid": boot_pid,
                "bootstrap_already_ready": boot_already_ready,
                "watchdog_pid": wd_pid,
                "colab_home": str(runner.home),
                "created_at": time.time(),
            }
            warm_meta_work = work_dir_res / "warm_session.json"
            warm_meta_scratch = runner.scratch_dir / "warm_session.json"
            atomic_write_json(warm_meta_work, warm_meta)
            atomic_write_json(warm_meta_scratch, warm_meta)

            if args.wait_ready and boot_pid is not None and not boot_already_ready:
                print(f"[colab-async] --wait-ready set: waiting for remote bootstrap PID={boot_pid}...", flush=True)
                bst = runner.poll_remote_job(
                    boot_pid,
                    REMOTE_BOOTSTRAP_STATUS,
                    REMOTE_BOOTSTRAP_LOG,
                    args.poll_interval_sec,
                    args.max_job_sec,
                    terminal_states=("ready", "done", "failed"),
                    initial_delay=min(5.0, args.poll_interval_sec),
                )
                if bst.get("state") not in ("ready", "done"):
                    raise RuntimeError(f"Warmup bootstrap failed: {bst}")

            keep_warm_session = True
            print(f"[colab-async] Warmup ready to reuse: --reuse-session --session {session}", flush=True)
            print(
                f"[colab-async] Session metadata saved -> {warm_meta_work} "
                f"(idle watchdog={args.idle_timeout_sec:.0f}s; stop manually: `colab stop -s {session}`)",
                flush=True,
            )
            return 0

        # Non-warmup tasks disarm any idle watchdog immediately.
        runner.touch_active_job_lock(job_tag=args.task)

        if args.task == "script":
            if not args.script or not args.script.is_file():
                raise FileNotFoundError(f"Missing --script: {args.script}")
            for pair in args.upload:
                loc, rem = pair.rsplit(":", 1) if pair.count(":") >= 2 else pair.split(":", 1)
                print(f"[colab-async] Uploading {loc} -> {rem}", flush=True)
                runner.upload_file(Path(loc), rem)
            rem_script = f"/content/work/{args.script.name}"
            runner.upload_file(args.script, rem_script)
            status_rem = "/content/work/job_status.json"
            script_args = list(args.script_args)
            if script_args and script_args[0] == "--":
                script_args = script_args[1:]
            wrap_code = (
                "import json,os,subprocess,sys,time;"
                "st='/content/work/job_status.json';"
                "def ws(d):"
                " tmp=st+'.tmp';"
                " f=open(tmp,'w',encoding='utf-8');"
                " f.write(json.dumps(d)); f.close();"
                " os.replace(tmp,st);"
                "ws({'state':'running','ts':time.time()});"
                "rc=subprocess.run([sys.executable,'-u']+sys.argv[1:]).returncode;"
                "ws({'state':'done' if rc==0 else 'failed','exit_code':rc,'ts':time.time()});"
                "sys.exit(rc)"
            )
            wrap_cmd = ["python3", "-u", "-c", wrap_code, rem_script, *script_args]
            final = runner.launch_and_poll(wrap_cmd, status_rem, "/content/work/job.log", args.poll_interval_sec, args.max_job_sec)
            if final.get("state") != "done" or final.get("exit_code") != 0:
                print(f"[colab-async] Remote script failed: {final}", file=sys.stderr)
                ec = final.get("exit_code")
                return int(ec) if isinstance(ec, int) and ec != 0 else 1
            for pair in args.download:
                rem, loc = pair.split(":", 1)
                print(f"[colab-async] Downloading {rem} -> {loc}", flush=True)
                runner.download_file(rem, Path(loc))
            return 0

        spec_by_key = {spec["key"]: spec for spec in pending_specs}

        if args.task == "separate":
            runner.prepare_run_workspace(
                "/content/work/sep_status.json",
                [s["key"] for s in pending_specs],
                force_clean_outputs=args.force,
            )
            # Opt A: Launch remote bootstrap IMMEDIATELY (t=0) before uploading inputs!
            boot_pid, _ = runner.ensure_remote_bootstrap(
                model=args.model,
                overlap=args.overlap,
                whisper_model=None,
                include_whisper=False,
            )
            remote_jobs = []
            for spec in pending_specs:
                key = spec["key"]
                ext = spec["src_local"].suffix or ".flac"
                rem_src = f"/content/work/in/{key}{ext}"
                rem_ready = f"{rem_src}.ready"
                remote_jobs.append({
                    "key": key,
                    "chapter": spec["chapter"],
                    "src": rem_src,
                    "ready_marker": rem_ready,
                    "trim_sec": spec["trim_sec"],
                })
            cfg_loc = runner.scratch_dir / "sep_cfg.json"
            worker_loc = runner.scratch_dir / "sep_worker.py"
            atomic_write_json(cfg_loc, {
                "model": args.model,
                "overlap": args.overlap,
                "jobs": remote_jobs,
                "queue_mode": True,
                "bootstrap_status_file": REMOTE_BOOTSTRAP_STATUS,
                "bootstrap_pid": boot_pid,
                "upload_done_file": REMOTE_UPLOAD_DONE,
                "upload_abort_file": REMOTE_UPLOAD_ABORT,
                "out_dir": "/content/work/out",
                "tmp_dir": "/content/work/tmp",
                "status_file": "/content/work/sep_status.json",
                "drive_out_dir": args.drive_out_dir,
            })
            worker_loc.write_text(REMOTE_SEP_WORKER, encoding="utf-8")
            runner.upload_file(cfg_loc, "/content/work/sep_cfg.json")
            runner.upload_file(worker_loc, "/content/work/sep_worker.py")
            worker_pid = runner.launch_background(
                ["python3", "-u", "/content/work/sep_worker.py", "/content/work/sep_cfg.json"],
                "/content/work/sep_status.json",
                "/content/work/sep.log",
            )
            print(f"[colab-async] Launched streaming sep worker PID={worker_pid}; uploading {len(pending_specs)} input(s) in parallel with bootstrap...", flush=True)

            try:
                for spec, rjob in zip(pending_specs, remote_jobs):
                    src = spec["src_local"]
                    print(f"[colab-async] Uploading {src.name} -> {rjob['src']} (+ .ready)", flush=True)
                    runner.upload_file(src, rjob["src"], ready_marker=rjob["ready_marker"])
                runner.write_remote_flag(REMOTE_UPLOAD_DONE, {"count": len(remote_jobs)})
            except BaseException as up_exc:
                try:
                    runner.write_remote_flag(REMOTE_UPLOAD_ABORT, {"error": str(up_exc)[:500]})
                except Exception:
                    pass
                raise

            def _sync_sep(st: dict, *, raise_on_err: bool = False) -> None:
                for key in st.get("completed", []):
                    if key in landed or key not in spec_by_key:
                        continue
                    spec = spec_by_key[key]
                    ch = spec["chapter"]
                    dst_wav = spec["vocals_dir"] / f"{ch}_vocals.wav"
                    try:
                        runner.download_file(f"/content/work/out/{key}_vocals.wav", dst_wav)
                        landed.add(key)
                        print(f"[colab-async] Landed atomically ({len(landed)}/{len(pending_specs)}): {spec['proj_dir'].name}/{ch}_vocals.wav", flush=True)
                    except Exception as dl_exc:
                        if raise_on_err:
                            raise
                        print(f"[colab-async] WARN: transient download error for {key} (will retry next poll): {dl_exc}", flush=True)

            final = runner.poll_remote_job(
                worker_pid,
                "/content/work/sep_status.json",
                "/content/work/sep.log",
                args.poll_interval_sec,
                args.max_job_sec,
                on_poll=_sync_sep,
                initial_delay=0.0,
            )
            _sync_sep(final, raise_on_err=True)
            if final.get("state") == "done" and len(landed) == len(pending_specs):
                return 0
            raise RuntimeError(f"Remote separation incomplete: state={final.get('state')} landed={len(landed)}/{len(pending_specs)} err={final.get('error')}")

        # --task song-pack: Opt A (bootstrap || encode/upload + streaming .ready queue) + Opt ④ (multi-project batching)
        runner.prepare_run_workspace(
            "/content/work/songpack_status.json",
            [s["key"] for s in pending_specs],
            force_clean_outputs=args.force,
        )
        # Opt A t=0: Start remote bootstrap (pip + RoFormer + Whisper cache) BEFORE local FLAC encoding & uploading!
        boot_pid, _ = runner.ensure_remote_bootstrap(
            model=args.model,
            overlap=args.overlap,
            whisper_model=args.whisper_model,
            include_whisper=True,
        )

        remote_jobs = []
        for spec in pending_specs:
            key = spec["key"]
            rem_src = f"/content/work/in/{key}.flac"
            remote_jobs.append({
                "key": key,
                "chapter": spec["chapter"],
                "src": rem_src,
                "ready_marker": f"{rem_src}.ready",
                "do_raw": bool(spec["do_raw"]),
            })
        rjob_by_key = {rj["key"]: rj for rj in remote_jobs}

        cfg_loc = runner.scratch_dir / "songpack_cfg.json"
        worker_loc = runner.scratch_dir / "songpack_worker.py"
        atomic_write_json(cfg_loc, {
            "model": args.model,
            "overlap": args.overlap,
            "whisper_model": args.whisper_model,
            "jobs": remote_jobs,
            "queue_mode": True,
            "bootstrap_status_file": REMOTE_BOOTSTRAP_STATUS,
            "bootstrap_pid": boot_pid,
            "upload_done_file": REMOTE_UPLOAD_DONE,
            "upload_abort_file": REMOTE_UPLOAD_ABORT,
            "out_dir": "/content/work/out",
            "tmp_dir": "/content/work/tmp",
            "status_file": "/content/work/songpack_status.json",
            "drive_out_dir": args.drive_out_dir,
        })
        worker_loc.write_text(REMOTE_SONGPACK_WORKER, encoding="utf-8")
        runner.upload_file(LOCAL_GAP_SCRIPT, "/content/work/recover_asr_gaps.py")
        runner.upload_file(cfg_loc, "/content/work/songpack_cfg.json")
        runner.upload_file(worker_loc, "/content/work/songpack_worker.py")
        worker_pid = runner.launch_background(
            ["python3", "-u", "/content/work/songpack_worker.py", "/content/work/songpack_cfg.json"],
            "/content/work/songpack_status.json",
            "/content/work/songpack.log",
        )
        print(
            f"[colab-async] Launched streaming song-pack worker PID={worker_pid} for {len(pending_specs)} song(s) "
            f"across {len(proj_dirs)} project(s); overlapping local FLAC encode/upload with remote bootstrap...",
            flush=True,
        )

        up_dir = runner.scratch_dir / "up_flac"
        t_enc = time.perf_counter()
        total_mb = 0.0
        try:
            with ThreadPoolExecutor(max_workers=max(1, min(args.upload_workers, len(pending_specs)))) as ex:
                fut_to_key = {
                    ex.submit(prepare_upload_flac, spec["src_local"], up_dir / f"{spec['key']}.flac", spec["trim_sec"]): spec["key"]
                    for spec in pending_specs
                }
                uploaded_cnt = 0
                for fut in as_completed(fut_to_key):
                    key = fut_to_key[fut]
                    flac_loc = fut.result()
                    rj = rjob_by_key[key]
                    sz_mb = flac_loc.stat().st_size / (1024 * 1024)
                    total_mb += sz_mb
                    uploaded_cnt += 1
                    print(
                        f"[colab-async] Uploading [{uploaded_cnt}/{len(pending_specs)}] {flac_loc.name} "
                        f"({sz_mb:.1f} MB) -> {rj['src']} (+ .ready)",
                        flush=True,
                    )
                    try:
                        runner.upload_file(flac_loc, rj["src"], ready_marker=rj["ready_marker"])
                    finally:
                        flac_loc.unlink(missing_ok=True)
            runner.write_remote_flag(REMOTE_UPLOAD_DONE, {"count": len(pending_specs)})
            print(
                f"[colab-async] Pre-encoded & streamed {len(pending_specs)} song(s) ({total_mb:.1f} MB) "
                f"in {time.perf_counter() - t_enc:.1f}s.",
                flush=True,
            )
        except BaseException as up_exc:
            try:
                runner.write_remote_flag(REMOTE_UPLOAD_ABORT, {"error": str(up_exc)[:500]})
            except Exception:
                pass
            raise
        finally:
            shutil.rmtree(up_dir, ignore_errors=True)

        dl_dir = runner.scratch_dir / "dl_flac"
        dl_dir.mkdir(parents=True, exist_ok=True)

        def _sync_songpack(st: dict, *, raise_on_err: bool = False) -> None:
            raw_done = set(st.get("raw_completed") or [])
            for key in st.get("completed", []):
                if key in landed or key not in spec_by_key:
                    continue
                spec = spec_by_key[key]
                ch = spec["chapter"]
                p_asr = spec["asr_dir"]
                p_vocals = spec["vocals_dir"]
                try:
                    runner.download_file(f"/content/work/out/{key}_asr.json", p_asr / f"{ch}_asr.json")
                    if key in raw_done:
                        runner.download_file(f"/content/work/out/{key}_raw_asr.json", p_asr / f"{ch}_raw_asr.json")
                    loc_flac = dl_dir / f"{key}_vocals.flac"
                    runner.download_file(f"/content/work/out/{key}_vocals.flac", loc_flac)
                    decode_vocals_flac_to_wav(loc_flac, p_vocals / f"{ch}_vocals.wav")
                    landed.add(key)
                    print(
                        f"[colab-async] Landed atomically ({len(landed)}/{len(pending_specs)}): "
                        f"{spec['proj_dir'].name}/{ch}_asr.json + {ch}_vocals.wav",
                        flush=True,
                    )
                except Exception as dl_exc:
                    if raise_on_err:
                        raise
                    print(f"[colab-async] WARN: transient sync error for {key} (will retry next poll): {dl_exc}", flush=True)

        final = runner.poll_remote_job(
            worker_pid,
            "/content/work/songpack_status.json",
            "/content/work/songpack.log",
            args.poll_interval_sec,
            args.max_job_sec,
            on_poll=_sync_songpack,
            initial_delay=0.0,
        )
        _sync_songpack(final, raise_on_err=True)
        shutil.rmtree(dl_dir, ignore_errors=True)
        if final.get("state") == "done" and len(landed) == len(pending_specs):
            return 0
        raise RuntimeError(f"Remote song-pack incomplete: state={final.get('state')} landed={len(landed)}/{len(pending_specs)} err={final.get('error')}")
    except Exception as exc:
        print(f"[colab-async] Remote execution interrupted: {exc}", file=sys.stderr, flush=True)
        if args.auto_fallback and args.task in ("song-pack", "separate"):
            remaining_specs = [spec for spec in pending_specs if spec["key"] not in landed]
            if not remaining_specs:
                return 0
            print(f"[colab-async] Mid-run failover -> finishing {len(remaining_specs)} unlanded chapter(s) locally...", flush=True)
            if not args.keep_session:
                print(f"[colab-async] Stopping session {session} before local fallback...", flush=True)
                runner.stop()
            return run_multi_project_fallback(args, remaining_specs, args.task)
        return 1
    finally:
        if not keep_warm_session:
            if not args.keep_session and not runner._stopped:
                print(f"[colab-async] Stopping session {session}...", flush=True)
                runner.stop()
                runner.check_orphan_assignments()
            elif not args.keep_session:
                runner.check_orphan_assignments()
            shutil.rmtree(runner.scratch_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
