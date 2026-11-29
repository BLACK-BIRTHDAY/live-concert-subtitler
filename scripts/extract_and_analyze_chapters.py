#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Sample-accurate chapter extractor + 1s acoustic structure analyzer (pure local).

Key optimizations:
  - Auto-detects primary audio codec from ffprobe JSON:
      * Uncompressed PCM (pcm_s24le / pcm_s16le / ...): slices each chapter DIRECTLY
        from MKV in parallel (zero 1.8 GB full_audio.wav intermediate disk I/O!).
      * Compressed lossless/lossy (flac / truehd / dts / aac): decodes once to temp
        24-bit RF64-capable WAV on D:\<proj>\tmp, slices in parallel, and deletes temp
        WAV immediately in a try...finally block.
  - Priority-first extraction (--priority-first N): extracts the first N chapters first
    with atomic os.replace() so vocal separation can start immediately while remaining
    chapters finish in parallel.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from lcs_common import (
    atomic_write_json,
    atomic_write_text,
    read_json,
    run_subprocess_utf8,
    setup_d_drive_env,
)


def run_ffmpeg(args: list[str]) -> None:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args]
    res = run_subprocess_utf8(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed (rc={res.returncode}): {' '.join(cmd)}\n{res.stderr}")


def ensure_probe(mkv_path: Path, probe_json: Path) -> dict[str, Any]:
    if probe_json.exists() and probe_json.stat().st_size > 0:
        data = read_json(probe_json)
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {probe_json}, got {type(data).__name__}")
        return data

    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", "-show_chapters", str(mkv_path),
    ]
    res = run_subprocess_utf8(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed (rc={res.returncode}) on {mkv_path}:\n{res.stderr}")
    data = json.loads(res.stdout)
    if not isinstance(data, dict):
        raise ValueError(f"Unexpected ffprobe JSON root type: {type(data).__name__}")
    atomic_write_text(probe_json, res.stdout, encoding="utf-8")
    return data


def detect_primary_audio_info(probe: dict[str, Any]) -> tuple[str, float]:
    """Return ``(codec_name, stream_start_time_sec)`` for the primary audio stream."""
    for st in probe.get("streams", []):
        if st.get("codec_type") == "audio":
            codec = str(st.get("codec_name") or "").lower()
            try:
                start_time = float(st.get("start_time") or 0.0)
            except (TypeError, ValueError):
                start_time = 0.0
            if not math.isfinite(start_time):
                start_time = 0.0
            return codec, start_time
    return "", 0.0


def detect_primary_audio_codec(probe: dict[str, Any]) -> str:
    codec, _ = detect_primary_audio_info(probe)
    return codec


def _is_valid_existing_chapter(flac_path: Path, wav_path: Path) -> bool:
    if not flac_path.exists() or not wav_path.exists():
        return False
    try:
        if flac_path.stat().st_size <= 0 or wav_path.stat().st_size <= 44:
            return False
        with wave.open(str(wav_path), "rb") as wf:
            return wf.getnframes() > 0 and wf.getframerate() > 0
    except (OSError, wave.Error):
        return False


def _chapter_file_result(
    ch_idx: int,
    start: float,
    end: float,
    flac_path: Path,
    wav_path: Path,
    *,
    skipped: bool = False,
) -> dict[str, Any]:
    dur = max(0.0, end - start)
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        actual_dur = (wf.getnframes() / float(sr)) if sr > 0 else 0.0
    return {
        "chapter": ch_idx,
        "start": round(start, 3),
        "end": round(end, 3),
        "duration": round(dur, 3),
        "actual_wav_duration": round(actual_dur, 3),
        "dur_diff_ms": round(abs(actual_dur - dur) * 1000.0, 2),
        "flac_bytes": flac_path.stat().st_size,
        "wav_bytes": wav_path.stat().st_size,
        "skipped": skipped,
    }


def extract_chapter(
    ch_idx: int,
    start: float,
    end: float,
    src_path: Path,
    out_flac_dir: Path,
    out_16k_dir: Path,
    is_mkv_direct: bool,
    *,
    audio_start_time: float = 0.0,
    skip_existing: bool = False,
) -> dict[str, Any]:
    dur = max(0.0, end - start)
    flac_path = out_flac_dir / f"ch{ch_idx:02d}.flac"
    wav_path = out_16k_dir / f"ch{ch_idx:02d}.wav"

    if skip_existing and _is_valid_existing_chapter(flac_path, wav_path):
        return _chapter_file_result(ch_idx, start, end, flac_path, wav_path, skipped=True)

    # Align seek offsets consistently between direct MKV container PTS seeking
    # and decoded full_wav (whose sample 0 sits at the audio stream's start_time).
    if is_mkv_direct:
        seek_start = max(0.0, start)
        seek_dur = dur
    else:
        seek_start = max(0.0, start - audio_start_time)
        rel_end = max(seek_start, end - audio_start_time)
        seek_dur = max(0.0, rel_end - seek_start)

    tag = f"{os.getpid()}.{threading.get_ident()}"
    tmp_flac = out_flac_dir / f".ch{ch_idx:02d}.{tag}.tmp.flac"
    tmp_wav = out_16k_dir / f".ch{ch_idx:02d}.{tag}.tmp.wav"
    map_args = ["-vn", "-map", "0:a:0"] if is_mkv_direct else []

    try:
        # Single ffmpeg pass with two outputs halves input seeking/demuxing overhead.
        run_ffmpeg([
            "-ss", f"{seek_start:.6f}",
            "-i", str(src_path),
            "-t", f"{seek_dur:.6f}",
            *map_args, "-c:a", "flac", "-compression_level", "5", str(tmp_flac),
            *map_args, "-t", f"{seek_dur:.6f}", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(tmp_wav),
        ])
        os.replace(tmp_flac, flac_path)
        os.replace(tmp_wav, wav_path)
    finally:
        tmp_flac.unlink(missing_ok=True)
        tmp_wav.unlink(missing_ok=True)

    return _chapter_file_result(ch_idx, start, end, flac_path, wav_path, skipped=False)


def analyze_wav(wav_path: Path, ch_idx: int, start: float, end: float) -> dict[str, Any]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    total_sec = (len(samples) / float(sr)) if sr > 0 else 0.0
    n_secs = int(math.ceil(total_sec)) if total_sec > 0.0 else 0

    rms_db: list[float] = []
    low_ratio: list[float] = []
    mid_ratio: list[float] = []

    for s in range(n_secs):
        seg = samples[s * sr : min((s + 1) * sr, len(samples))]
        if len(seg) < 160:
            continue
        rms = float(np.sqrt(np.mean(seg * seg)) + 1e-9)
        db = 20.0 * math.log10(rms)
        rms_db.append(round(db, 1))

        spec = np.abs(np.fft.rfft(seg)) ** 2
        freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
        tot = float(np.sum(spec) + 1e-12)
        low_e = float(np.sum(spec[freqs < 300])) / tot
        mid_e = float(np.sum(spec[(freqs >= 300) & (freqs <= 3400)])) / tot
        low_ratio.append(round(low_e, 3))
        mid_ratio.append(round(mid_e, 3))

    arr_db = np.array(rms_db, dtype=np.float32)
    if len(arr_db) == 0:
        return {
            "chapter": ch_idx,
            "abs_start": round(start, 3),
            "abs_end": round(end, 3),
            "duration": round(total_sec, 3),
            "overall_mean_db": -120.0,
            "overall_max_db": -120.0,
            "p10_db": -120.0,
            "p50_db": -120.0,
            "p90_db": -120.0,
            "loud_secs": 0,
            "quiet_or_silent_secs": 0,
            "segments": [],
        }

    def classify(db: float) -> str:
        if db < -45.0:
            return "silent"
        if db < -24.0:
            return "quiet"
        if db < -15.0:
            return "mid"
        return "loud"

    smooth_db = [
        float(np.median(arr_db[max(0, i - 1) : min(len(arr_db), i + 2)]))
        for i in range(len(arr_db))
    ]

    segments: list[dict[str, Any]] = []
    if smooth_db:
        cur_state = classify(smooth_db[0])
        seg_start = 0
        for i in range(1, len(smooth_db)):
            st = classify(smooth_db[i])
            if st != cur_state:
                seg_dbs = arr_db[seg_start:i]
                segments.append({
                    "rel_start": seg_start,
                    "rel_end": i,
                    "abs_start": round(start + seg_start, 1),
                    "abs_end": round(start + i, 1),
                    "dur": i - seg_start,
                    "level": cur_state,
                    "mean_db": round(float(np.mean(seg_dbs)), 1),
                    "mean_low_ratio": round(float(np.mean(low_ratio[seg_start:i])), 2),
                    "mean_mid_ratio": round(float(np.mean(mid_ratio[seg_start:i])), 2),
                })
                cur_state = st
                seg_start = i
        seg_dbs = arr_db[seg_start:]
        segments.append({
            "rel_start": seg_start,
            "rel_end": len(smooth_db),
            "abs_start": round(start + seg_start, 1),
            "abs_end": round(start + len(smooth_db), 1),
            "dur": len(smooth_db) - seg_start,
            "level": cur_state,
            "mean_db": round(float(np.mean(seg_dbs)), 1),
            "mean_low_ratio": round(float(np.mean(low_ratio[seg_start:])), 2),
            "mean_mid_ratio": round(float(np.mean(mid_ratio[seg_start:])), 2),
        })

    merged: list[dict[str, Any]] = []
    for seg in segments:
        if merged and (seg["dur"] < 3 or merged[-1]["level"] == seg["level"]):
            prev = merged[-1]
            prev["rel_end"] = seg["rel_end"]
            prev["abs_end"] = seg["abs_end"]
            prev["dur"] = prev["rel_end"] - prev["rel_start"]
        else:
            merged.append(dict(seg))

    # Recompute acoustic averages across final merged spans.
    for seg in merged:
        rs, re_ = seg["rel_start"], seg["rel_end"]
        seg_dbs = arr_db[rs:re_]
        if len(seg_dbs) > 0:
            seg["mean_db"] = round(float(np.mean(seg_dbs)), 1)
            seg["mean_low_ratio"] = round(float(np.mean(low_ratio[rs:re_])), 2)
            seg["mean_mid_ratio"] = round(float(np.mean(mid_ratio[rs:re_])), 2)

    return {
        "chapter": ch_idx,
        "abs_start": round(start, 3),
        "abs_end": round(end, 3),
        "duration": round(total_sec, 3),
        "overall_mean_db": round(float(np.mean(arr_db)), 1),
        "overall_max_db": round(float(np.max(arr_db)), 1),
        "p10_db": round(float(np.percentile(arr_db, 10)), 1),
        "p50_db": round(float(np.percentile(arr_db, 50)), 1),
        "p90_db": round(float(np.percentile(arr_db, 90)), 1),
        "loud_secs": int(np.sum(arr_db >= -15.0)),
        "quiet_or_silent_secs": int(np.sum(arr_db < -24.0)),
        "segments": merged,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Sample-accurate chapter extractor & acoustic analyzer.")
    p.add_argument("--mkv", type=Path, required=True, help="Source concert MKV/MP4 video path.")
    p.add_argument("--proj-dir", type=Path, required=True, help="Project working directory on D: drive.")
    p.add_argument("--probe-json", type=Path, default=None, help="Optional existing probe.json path.")
    p.add_argument("--workers", type=int, default=6, help="Parallel ffmpeg slice workers (default 6).")
    p.add_argument("--priority-first", type=int, default=4, help="Extract first N chapters first for streaming separation.")
    p.add_argument("--force-full-decode", action="store_true", help="Force intermediate full 24-bit WAV decode even for PCM.")
    p.add_argument("--skip-existing", action="store_true", help="Skip chapters whose FLAC + 16k WAV already exist and are valid.")
    args = p.parse_args()

    t0 = time.perf_counter()
    proj = args.proj_dir.resolve()
    out_16k = proj / "audio" / "chapters_16k"
    out_flac = proj / "audio" / "chapters_flac"
    tmp_dir = proj / "tmp" / "audio"
    probe_json = args.probe_json or (proj / "audio" / "probe.json")
    struct_json = proj / "audio" / "chapter_audio_structure.json"

    for d in (out_16k, out_flac, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)
    setup_d_drive_env(proj, extra={"TEMP": str(tmp_dir), "TMP": str(tmp_dir), "TMPDIR": str(tmp_dir)})

    probe = ensure_probe(args.mkv, probe_json)
    chapters = probe.get("chapters", [])
    if not chapters:
        raise RuntimeError(f"No chapters found in {probe_json}")

    codec, audio_start_time = detect_primary_audio_info(probe)
    direct_pcm = codec.startswith("pcm_") and not args.force_full_decode
    indexed = [(i, float(ch["start_time"]), float(ch["end_time"])) for i, ch in enumerate(chapters, 1)]

    need_extract = [
        (i, st, en)
        for i, st, en in indexed
        if not (
            args.skip_existing
            and _is_valid_existing_chapter(out_flac / f"ch{i:02d}.flac", out_16k / f"ch{i:02d}.wav")
        )
    ]

    full_wav = tmp_dir / f"full_audio_48k_s24.{os.getpid()}.wav"
    t_ext = time.perf_counter()
    results: list[dict[str, Any]] = []

    try:
        if not need_extract:
            print(f"[extract] All {len(indexed)} chapters already exist (--skip-existing); skipping ffmpeg extraction.", flush=True)
            src_path = args.mkv
        elif direct_pcm:
            print(
                f"[extract] Detected uncompressed PCM ({codec}, start_time={audio_start_time:.3f}s) "
                "-> direct per-chapter MKV slicing (0 temp full WAV I/O)",
                flush=True,
            )
            src_path = args.mkv
        else:
            print(
                f"[extract] Detected compressed audio ({codec or 'unknown'}, start_time={audio_start_time:.3f}s) "
                f"-> single-pass 24-bit RF64 WAV decode to {full_wav}...",
                flush=True,
            )
            t_dec = time.perf_counter()
            run_ffmpeg([
                "-i", str(args.mkv),
                "-vn", "-map", "0:a:0",
                "-c:a", "pcm_s24le", "-rf64", "auto",
                str(full_wav),
            ])
            print(f"[extract] Decoded in {time.perf_counter() - t_dec:.1f}s ({full_wav.stat().st_size / 1e9:.2f} GB)", flush=True)
            src_path = full_wav

        pri_n = max(0, min(args.priority_first, len(indexed)))
        batches = [indexed[:pri_n], indexed[pri_n:]] if pri_n > 0 else [indexed]

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            for b_idx, batch in enumerate(batches):
                if not batch:
                    continue
                futs = [
                    ex.submit(
                        extract_chapter,
                        i, st, en,
                        src_path, out_flac, out_16k, direct_pcm,
                        audio_start_time=audio_start_time,
                        skip_existing=args.skip_existing,
                    )
                    for i, st, en in batch
                ]
                for f in as_completed(futs):
                    results.append(f.result())
                if b_idx == 0 and pri_n > 0 and len(batches) > 1 and batches[1] and need_extract:
                    print(
                        f"[extract] Priority batch ch01..ch{pri_n:02d} ready ({time.perf_counter() - t_ext:.1f}s) "
                        "— vocal separation can start now!",
                        flush=True,
                    )
    finally:
        full_wav.unlink(missing_ok=True)

    results.sort(key=lambda x: x["chapter"])
    skipped_cnt = sum(1 for r in results if r.get("skipped"))
    print(
        f"[extract] Extracted {len(results) - skipped_cnt}/{len(results)} chapters "
        f"(skipped={skipped_cnt}) in {time.perf_counter() - t_ext:.1f}s",
        flush=True,
    )

    t_ana = time.perf_counter()
    analyses = [
        analyze_wav(out_16k / f"ch{i:02d}.wav", i, st, en)
        for i, st, en in indexed
    ]
    print(f"[extract] Analyzed acoustic structure in {time.perf_counter() - t_ana:.1f}s", flush=True)

    max_diff_ms = max((r["dur_diff_ms"] for r in results), default=0.0)
    summary = {
        "mkv": str(args.mkv),
        "audio_codec": codec,
        "audio_start_time": round(audio_start_time, 6),
        "extract_mode": "pcm_direct_slice" if direct_pcm else "full_wav_decode",
        "max_chapter_dur_diff_ms": max_diff_ms,
        "total_extract_sec": round(time.perf_counter() - t0, 1),
        "total_flac_mb": round(sum(r["flac_bytes"] for r in results) / (1024 * 1024), 1),
        "total_wav_mb": round(sum(r["wav_bytes"] for r in results) / (1024 * 1024), 1),
        "files": results,
        "structure": analyses,
    }
    atomic_write_json(struct_json, summary)
    print(
        f"[extract] Wrote {struct_json} | mode={summary['extract_mode']} | "
        f"max_diff={max_diff_ms}ms | FLAC={summary['total_flac_mb']}MB WAV={summary['total_wav_mb']}MB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
