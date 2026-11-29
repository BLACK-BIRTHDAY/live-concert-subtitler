#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Parameterized Producer-Consumer Song ASR Runner (CPU INT8, dynamic queue, D-drive isolated).

Features:
  - Fully parameterized via --proj-dir / --manifest / --chapters / --force / --fast-lrc-report.
  - Default `--out-dir` writes directly to `<proj-dir>/align/asr` (matching `align_lyrics.py`,
    `recover_asr_gaps.py`, and `colab_async_runner.py`).
  - Dynamic shared task queue across persistent `ProcessPoolExecutor` workers (eliminating
    static-sharding worker starvation and sequential wait blocking).
  - Automatically polls for atomically landed `<ch>_vocals.wav` files via `soundfile.info()`.
  - Skips click-track eligible chapters reported by `fast_lrc_check.py` (when `--fast-lrc-report` is passed).
  - Supports `--raw-chapters` for whispered/spoken raw-audio cross-checks (`<ch>_raw_asr.json`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
import time
from pathlib import Path
from typing import Any

import soundfile as sf

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from lcs_common import (
    atomic_write_json,
    is_song_chapter,
    load_manifest,
    normalize_chapter_id,
    read_json,
    setup_d_drive_env,
)


def is_wav_ready(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        if path.stat().st_size < 1024:
            return False
        info = sf.info(str(path))
        return info.frames > 0 and info.samplerate > 0
    except (OSError, sf.LibsndfileError, RuntimeError):
        return False


def transcribe_one(
    model: Any,
    audio_path: Path,
    out_path: Path,
    tag: str,
    *,
    model_name: str = "large-v3-turbo",
    language: str = "ja",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    segs_iter, info = model.transcribe(
        str(audio_path),
        language=language,
        beam_size=5,
        vad_filter=False,
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    segments: list[dict[str, Any]] = []
    word_count = 0
    prob_sum = 0.0
    for s in segs_iter:
        words = []
        for w in (s.words or []):
            p = float(w.probability)
            words.append({
                "start": round(float(w.start), 3),
                "end": round(float(w.end), 3),
                "word": w.word,
                "prob": round(p, 3),
            })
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
    mean_word_prob = round(prob_sum / word_count, 3) if word_count else 0.0
    payload = {
        "tag": tag,
        "audio": str(audio_path),
        "duration": round(float(info.duration), 3),
        "model": model_name,
        "compute_type": "int8",
        "vad_filter": False,
        "condition_on_previous_text": False,
        "elapsed_sec": round(dt, 2),
        "speed_x": round(float(info.duration) / dt, 2) if dt > 0 else 0.0,
        "segment_count": len(segments),
        "word_count": word_count,
        "mean_word_prob": mean_word_prob,
        "segments": segments,
    }
    atomic_write_json(out_path, payload)
    print(
        f"[OK] {tag}: {info.duration:.1f}s -> {len(segments)} segs, {word_count} words "
        f"(p={mean_word_prob:.3f}) in {dt:.1f}s ({payload['speed_x']:.2f}x RT)",
        flush=True,
    )
    return {
        "tag": tag,
        "elapsed_sec": payload["elapsed_sec"],
        "mean_word_prob": mean_word_prob,
        "words": word_count,
    }


_WORKER_MODEL: Any = None
_WORKER_MODEL_NAME: str = "large-v3-turbo"


def _init_asr_worker(
    proj_dir_str: str,
    cpu_threads: int,
    model_name: str,
    local_files_only: bool,
) -> None:
    global _WORKER_MODEL, _WORKER_MODEL_NAME
    proj = Path(proj_dir_str)
    tmp = proj / "tmp" / "song_asr"
    tmp.mkdir(parents=True, exist_ok=True)
    setup_d_drive_env(proj, extra={"TEMP": str(tmp), "TMP": str(tmp), "TMPDIR": str(tmp)})
    from faster_whisper import WhisperModel

    t0 = time.perf_counter()
    _WORKER_MODEL_NAME = model_name
    _WORKER_MODEL = WhisperModel(
        model_name,
        device="cpu",
        compute_type="int8",
        cpu_threads=cpu_threads,
        num_workers=1,
        local_files_only=local_files_only,
    )
    print(
        f"[W pid={os.getpid()}] Loaded {model_name} INT8 ({cpu_threads}T) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


def _worker_transcribe_task(
    tag: str,
    wav_str: str,
    out_str: str,
    language: str,
) -> dict[str, Any]:
    wav_path = Path(wav_str)
    out_path = Path(out_str)
    print(f"[W pid={os.getpid()}] RUN {tag} <- {wav_path.name}", flush=True)
    return transcribe_one(
        _WORKER_MODEL,
        wav_path,
        out_path,
        tag,
        model_name=_WORKER_MODEL_NAME,
        language=language,
    )


def _run_single_process(
    tasks: list[tuple[str, Path, Path]],
    *,
    model_name: str,
    language: str,
    cpu_threads: int,
    local_files_only: bool,
    max_wait_sec: float,
    poll_sec: float,
) -> list[dict[str, Any]]:
    from faster_whisper import WhisperModel

    t0 = time.perf_counter()
    model = WhisperModel(
        model_name,
        device="cpu",
        compute_type="int8",
        cpu_threads=cpu_threads,
        num_workers=1,
        local_files_only=local_files_only,
    )
    print(
        f"[W0] Loaded {model_name} INT8 ({cpu_threads}T) in {time.perf_counter() - t0:.1f}s | {len(tasks)} tasks",
        flush=True,
    )

    pending = list(tasks)
    results: list[dict[str, Any]] = []
    waited = 0.0
    while pending:
        ready_item = next((item for item in pending if is_wav_ready(item[1])), None)
        if ready_item is not None:
            waited = 0.0
            tag, wav, out = ready_item
            print(f"[W0] RUN {tag} <- {wav.name}", flush=True)
            results.append(transcribe_one(model, wav, out, tag, model_name=model_name, language=language))
            pending.remove(ready_item)
        else:
            if waited == 0.0:
                print(f"[W0] Waiting for {[x[0] for x in pending[:4]]}...", flush=True)
            if waited >= max_wait_sec:
                raise TimeoutError(f"Worker 0 timed out waiting for {[x[0] for x in pending]}")
            time.sleep(poll_sec)
            waited += poll_sec
    return results


def _run_dynamic_pool(
    proj: Path,
    tasks: list[tuple[str, Path, Path]],
    *,
    n_workers: int,
    model_name: str,
    language: str,
    cpu_threads: int,
    local_files_only: bool,
    max_wait_sec: float,
    poll_sec: float,
) -> list[dict[str, Any]]:
    """Dispatch ready WAVs dynamically to persistent workers without static-shard starvation."""
    pending = list(tasks)
    results: list[dict[str, Any]] = []
    in_flight: dict[concurrent.futures.Future[dict[str, Any]], tuple[str, Path, Path]] = {}
    waited = 0.0
    logged_waiting = False

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_asr_worker,
        initargs=(str(proj), cpu_threads, model_name, local_files_only),
    ) as ex:
        while pending or in_flight:
            # Fill every idle worker slot with the next ready WAV.
            while pending and len(in_flight) < n_workers:
                ready_item = next((item for item in pending if is_wav_ready(item[1])), None)
                if ready_item is None:
                    break
                pending.remove(ready_item)
                waited = 0.0
                logged_waiting = False
                tag, wav, out = ready_item
                fut = ex.submit(_worker_transcribe_task, tag, str(wav), str(out), language)
                in_flight[fut] = ready_item

            if in_flight:
                if not pending:
                    for fut in concurrent.futures.as_completed(list(in_flight.keys())):
                        in_flight.pop(fut, None)
                        results.append(fut.result())
                else:
                    done, _ = concurrent.futures.wait(
                        in_flight.keys(),
                        timeout=poll_sec,
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    for fut in done:
                        in_flight.pop(fut, None)
                        results.append(fut.result())
            elif pending:
                if not logged_waiting:
                    print(f"[ASR-BATCH] Waiting for {[x[0] for x in pending[:4]]}...", flush=True)
                    logged_waiting = True
                if waited >= max_wait_sec:
                    raise TimeoutError(f"ASR pool timed out waiting for {[x[0] for x in pending]}")
                time.sleep(poll_sec)
                waited += poll_sec

    return results


def _parse_normalized_csv(raw_csv: str) -> list[str]:
    return list(
        dict.fromkeys(
            cid
            for item in raw_csv.split(",")
            if (cid := normalize_chapter_id(item))
        )
    )


def main() -> int:
    p = argparse.ArgumentParser(description="Parameterized multi-process CPU INT8 song ASR consumer.")
    p.add_argument("--proj-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--vocals-dir", type=Path, default=None)
    p.add_argument("--raw-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None, help="Output ASR JSON dir (default: <proj-dir>/align/asr)")
    p.add_argument("--chapters", type=str, default=None, help="Optional comma-separated song chapters, e.g. ch02,ch03")
    p.add_argument("--raw-chapters", type=str, default=None, help="Optional comma-separated raw cross-check chapters (whisper/adlib)")
    p.add_argument("--fast-lrc-report", type=Path, default=None, help="Optional fast_lrc_report.json whose eligible_chapters are skipped")
    p.add_argument("--model", type=str, default="large-v3-turbo", help="faster-whisper model name (default: large-v3-turbo)")
    p.add_argument("--language", type=str, default="ja", help="Whisper language code (default: ja)")
    p.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load Whisper weights from local HF cache only (default: True; pass --no-local-files-only to download)",
    )
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--max-wait-sec", type=float, default=600.0)
    p.add_argument("--poll-sec", type=float, default=2.0)
    p.add_argument("--force", action="store_true", help="Overwrite existing *_asr.json files (default skips existing)")
    args = p.parse_args()

    proj = args.proj_dir.resolve()
    tmp = proj / "tmp" / "song_asr"
    tmp.mkdir(parents=True, exist_ok=True)
    setup_d_drive_env(proj, extra={"TEMP": str(tmp), "TMP": str(tmp), "TMPDIR": str(tmp)})

    vocals_dir = args.vocals_dir or (proj / "audio" / "vocals_16k")
    raw_dir = args.raw_dir or (proj / "audio" / "chapters_16k")
    out_dir = args.out_dir or (proj / "align" / "asr")
    out_dir.mkdir(parents=True, exist_ok=True)

    skip_lrc: set[str] = set()
    if args.fast_lrc_report is not None:
        if not args.fast_lrc_report.exists():
            print(
                f"[ASR-BATCH] WARNING: --fast-lrc-report not found: {args.fast_lrc_report}",
                file=sys.stderr,
                flush=True,
            )
        else:
            rep = read_json(args.fast_lrc_report)
            if isinstance(rep, dict):
                skip_lrc = {
                    cid
                    for raw in (rep.get("eligible_chapters") or [])
                    if (cid := normalize_chapter_id(raw))
                }
                if skip_lrc:
                    print(f"[ASR-BATCH] Skipping fast-LRC eligible chapters: {sorted(skip_lrc)}", flush=True)

    if args.chapters:
        chapters = _parse_normalized_csv(args.chapters)
    else:
        manifest, _ = load_manifest(proj, explicit=args.manifest)
        chapters = list(
            dict.fromkeys(
                cid
                for ch in manifest.get("chapters", [])
                if is_song_chapter(ch)
                and (cid := normalize_chapter_id(ch.get("chapter_id") or ch.get("id")))
            )
        )

    tasks: list[tuple[str, Path, Path]] = []
    seen_tags: set[str] = set()
    for ch in chapters:
        if ch in skip_lrc:
            continue
        out_p = out_dir / f"{ch}_asr.json"
        if not args.force and out_p.exists():
            print(f"[ASR-BATCH] Skip existing {ch}", flush=True)
            continue
        if ch not in seen_tags:
            seen_tags.add(ch)
            tasks.append((ch, vocals_dir / f"{ch}_vocals.wav", out_p))

    if args.raw_chapters:
        for ch in _parse_normalized_csv(args.raw_chapters):
            tag = f"{ch}_raw"
            out_p = out_dir / f"{ch}_raw_asr.json"
            if not args.force and out_p.exists():
                continue
            if tag not in seen_tags:
                seen_tags.add(tag)
                tasks.append((tag, raw_dir / f"{ch}.wav", out_p))

    if not tasks:
        print("[ASR-BATCH] Nothing pending; all target ASR files exist or skipped.", flush=True)
        return 0

    t_start = time.perf_counter()
    n_workers = max(1, min(args.workers, len(tasks)))
    if n_workers == 1:
        _run_single_process(
            tasks,
            model_name=args.model,
            language=args.language,
            cpu_threads=args.cpu_threads,
            local_files_only=args.local_files_only,
            max_wait_sec=args.max_wait_sec,
            poll_sec=args.poll_sec,
        )
    else:
        _run_dynamic_pool(
            proj,
            tasks,
            n_workers=n_workers,
            model_name=args.model,
            language=args.language,
            cpu_threads=args.cpu_threads,
            local_files_only=args.local_files_only,
            max_wait_sec=args.max_wait_sec,
            poll_sec=args.poll_sec,
        )

    dt = time.perf_counter() - t_start
    print(f"[ASR-BATCH] DONE ({len(tasks)} tasks) in {dt / 60:.2f} min ({dt:.1f}s).", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
