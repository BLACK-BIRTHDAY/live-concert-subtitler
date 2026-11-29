#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1.5: Vocal-island gap recovery for Whisper 30s-window drops.

When faster-whisper encounters >10s of instrumental intro/bridge inside a 30s
window, it sometimes emits a hallucination ('初音ミク' / 'ご視聴ありがとう...')
and skips real singing inside the remainder of that 30s window (e.g., ch03
17-31s, ch02 234-249s). This pass detects uncovered active vocal islands in
each chXX_vocals.wav, transcribes ONLY those vocal-active slices (with no
leading silence), shifts timestamps back, deduplicates cleanly, and merges them.

Can be run standalone via CLI (`--proj-dir ...`) or imported directly by remote
Colab workers (`process_chapter_paths`) so local and Colab Stage 1.5 stay aligned.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

try:
    from lcs_common import (
        atomic_write_json,
        normalize_chapter_id,
        read_json,
        setup_d_drive_env as _lcs_setup_d_drive_env,
    )
    from lib_phonetic import (
        HALLUCINATION_RE,
        is_hallucination as _lib_is_hallucination,
        is_repetitive_garbage as _lib_is_repetitive_garbage,
    )
    from lib_rms import (
        adaptive_active_thresh,
        compute_rms_envelope,
        estimate_p95_db,
        frame_at,
        load_mono_16k,
        split_spans_at_valleys,
    )

    _USING_SHARED_LIBS = True
except ImportError:
    # Standalone fallback when uploaded solo to remote Colab (/content/work/recover_asr_gaps.py).
    import soundfile as _sf

    _USING_SHARED_LIBS = False
    HALLUCINATION_RE = re.compile(
        r"(?:"
        r"ご視聴|作詞・作曲|初音ミク|チャンネル登録|高評価|サブタイトル|字幕|ご覧いただき|"
        r"Thank you for watching|Thanks for watching|\bSubtitles by\b|(?<![A-Za-z])MBC(?![A-Za-z])|\bAmara\.org\b|"
        r"^\s*[\[\(（【]?\s*(?:拍手|音楽|効果音|歓声|無音|music|applause|laughter|silence)\s*[\]\)）】]?\s*$|"
        r"^\s*(?:ありがとうございました|お疲れ様でした|お疲れ様|おやすみなさい|おやすみ|"
        r"おはようございます|また会いましょう|またね|アーメン|早送り)[。、.!！?？♪\s]*$"
        r")",
        re.IGNORECASE,
    )
    _PUNCT_STRIP_FB = re.compile(r"[\s・、。,.\-!！?？♪★☆「」『』()（）\[\]【】\"'’‘~〜～]+")

    def _lcs_setup_d_drive_env(proj_dir: Path | str | None = None, *, extra: dict[str, str] | None = None) -> dict[str, str]:
        return {}

    def normalize_chapter_id(raw: Any) -> str:
        s = str(raw or "").strip()
        if not s:
            return ""
        m = re.match(r"^(?:ch)?0*(\d+)([_-][a-z0-9_-]+)?$", s, re.IGNORECASE)
        if m:
            return f"ch{int(m.group(1)):02d}{(m.group(2) or '').lower()}"
        return s.lower()

    def read_json(path: Path | str) -> Any:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))

    def atomic_write_json(path: Path | str, data: Any, *, indent: int = 2, ensure_ascii: bool = False) -> Path:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            tmp.write_text(json.dumps(data, indent=indent, ensure_ascii=ensure_ascii), encoding="utf-8")
            os.replace(tmp, dst)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return dst

    def _lib_is_repetitive_garbage(text: str, avg_logprob: float | None = None, target_phonetics: Any = None) -> bool:
        clean = _PUNCT_STRIP_FB.sub("", text)
        if len(clean) < 16:
            return False
        if avg_logprob is not None and avg_logprob < -1.2:
            min_len, min_extra = 16, 5
        elif avg_logprob is not None and avg_logprob > -0.5:
            min_len, min_extra = 36, 11
        else:
            min_len, min_extra = 24, 9
        if len(clean) < min_len:
            return False
        return any(re.search(rf"(.{{{u}}})\1{{{min_extra},}}", clean) for u in (1, 2, 3, 4))

    def _lib_is_hallucination(
        text: str,
        avg_logprob: float | None = None,
        no_speech_prob: float | None = None,
        allowed_phrases: Any = None,
        *,
        target_phonetics: Any = None,
    ) -> bool:
        t = (text or "").strip()
        if not t:
            return True
        if no_speech_prob is not None and no_speech_prob >= 0.90 and (avg_logprob is None or avg_logprob <= -1.0):
            return True
        if HALLUCINATION_RE.search(t):
            return True
        return _lib_is_repetitive_garbage(t, avg_logprob=avg_logprob)

    def load_mono_16k(path: Path | str, *, allow_resample: bool = True) -> tuple[np.ndarray, int]:
        y, sr = _sf.read(str(path), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1, dtype=np.float32)
        sr_int = int(sr)
        if sr_int != 16000:
            if not allow_resample:
                raise ValueError(f"Expected 16000 Hz audio for {path}, got {sr_int} Hz")
            n_out = max(1, int(round(len(y) * (16000.0 / sr_int))))
            x_old = np.linspace(0.0, 1.0, num=len(y), endpoint=False, dtype=np.float64)
            x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False, dtype=np.float64)
            y = np.interp(x_new, x_old, y.astype(np.float64)).astype(np.float32) if len(y) else y
            return y, 16000
        return np.asarray(y, dtype=np.float32), sr_int

    def compute_rms_envelope(y: np.ndarray, sr: int = 16000, hop_sec: float = 0.02, win_sec: float = 0.04) -> tuple[np.ndarray, np.ndarray]:
        if len(y) == 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
        hop = max(1, int(round(sr * hop_sec)))
        win = max(hop, int(round(sr * win_sec)))
        n_frames = max(1, (len(y) - win) // hop + 1)
        cs = np.concatenate(([0.0], np.cumsum(y.astype(np.float64) ** 2)))
        starts = np.arange(n_frames, dtype=np.int64) * hop
        ends = np.minimum(starts + win, len(y))
        mean_sq = (cs[ends] - cs[starts]) / np.maximum(1, ends - starts)
        rms_db = (10.0 * np.log10(np.maximum(mean_sq, 0.0) + 1e-12)).astype(np.float32)
        times = ((starts + win * 0.5) / float(sr)).astype(np.float32)
        return times, rms_db

    def frame_at(t: float, n_frames: int, hop_sec: float = 0.02, win_sec: float = 0.04) -> int:
        if n_frames <= 0:
            return 0
        return max(0, min(n_frames - 1, int(round((float(t) - win_sec * 0.5) / hop_sec))))

    def estimate_p95_db(rms_db: np.ndarray, *, quiet_floor_db: float = -55.0, fallback_db: float = -20.0) -> float:
        non_silent = rms_db[rms_db > quiet_floor_db]
        return float(np.percentile(non_silent, 95)) if len(non_silent) > 20 else float(fallback_db)

    def adaptive_active_thresh(rms_db: np.ndarray, *, floor_db: float = -36.0, drop_db: float = 15.0) -> float:
        return float(max(floor_db, estimate_p95_db(rms_db) - drop_db))

    def split_spans_at_valleys(
        spans: list[tuple[float, float]],
        rms_db: np.ndarray,
        times: np.ndarray,
        *,
        max_span: float = 10.0,
        overlap: float = 0.15,
        hop_sec: float = 0.02,
    ) -> list[tuple[float, float]]:
        min_allowed = max(2.0, 4.0 * overlap + 0.5)
        if max_span < min_allowed:
            raise ValueError(f"max_span ({max_span}) must be >= {min_allowed:.2f}")
        n = min(len(rms_db), len(times))
        out: list[tuple[float, float]] = []
        stack = [(float(a), float(b)) for a, b in reversed(spans) if float(b) > float(a)]
        while stack:
            g0, g1 = stack.pop()
            if g1 - g0 <= max_span:
                out.append((g0, g1))
                continue
            lo, hi = g0 + 0.35 * (g1 - g0), g0 + 0.65 * (g1 - g0)
            cut = 0.5 * (g0 + g1)
            if n > 0:
                i_lo = int(np.searchsorted(times[:n], lo, side="left"))
                i_hi = int(np.searchsorted(times[:n], hi, side="right"))
                if i_hi > i_lo:
                    cand = float(times[i_lo + int(np.argmin(rms_db[i_lo:i_hi]))])
                    if lo <= cand <= hi:
                        cut = cand
            stack.append((max(g0, cut - overlap), g1))
            stack.append((g0, min(g1, cut + overlap)))
        return out


# Hard broadcast/YouTube spam and anchored stage-direction noise tags.
# Soft farewells (e.g. おやすみなさい/またね/アーメン) and vocalizations (ラララ...) are
# never purged from confident Pass-1 orig_segs.
_HARD_HALL_RE = re.compile(
    r"(?:"
    r"ご視聴|作詞・作曲|初音ミク|チャンネル登録|高評価|サブタイトル|字幕|ご覧いただき|"
    r"Thank you for watching|Thanks for watching|\bSubtitles by\b|(?<![A-Za-z])MBC(?![A-Za-z])|\bAmara\.org\b|"
    r"^\s*[\[\(（【]?\s*(?:拍手|音楽|効果音|歓声|無音|music|applause|laughter|silence)\s*[\]\)）】]?\s*$"
    r")",
    re.IGNORECASE,
)


def is_repetitive_garbage(text: str, avg_logprob: float | None = None) -> bool:
    return _lib_is_repetitive_garbage(text, avg_logprob=avg_logprob)


def is_hallucination_text(
    text: str,
    avg_logprob: float | None = None,
    no_speech_prob: float | None = None,
    *,
    is_orig: bool = False,
) -> bool:
    """Safe hallucination filter backed by ``lib_phonetic``.

    Protects confident Pass-1 ``orig_segs`` from false deletion of real song
    lyrics (e.g. ``おやすみなさい``, ``またね``, ``アーメン``) and sung
    vocalizations (``ララララララ``), while always dropping hard spam tags and
    filtering low-confidence / recovered hallucinations strictly.
    """
    t = (text or "").strip()
    if not t:
        return True
    if _HARD_HALL_RE.search(t):
        return True
    if is_orig:
        confident_orig = (
            avg_logprob is not None
            and avg_logprob > -0.60
            and (no_speech_prob is None or no_speech_prob < 0.70)
        )
        if confident_orig:
            return False
    return _lib_is_hallucination(t, avg_logprob=avg_logprob, no_speech_prob=no_speech_prob)


def compute_rms_db(
    y: np.ndarray,
    sr: int,
    hop_sec: float = 0.02,
    win_sec: float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    return compute_rms_envelope(y, sr, hop_sec=hop_sec, win_sec=win_sec)


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _is_low_lp_long_garbage(seg: dict[str, Any]) -> bool:
    lp = _opt_float(seg.get("avg_logprob"))
    if lp is None or lp >= -1.5:
        return False
    return (float(seg["end"]) - float(seg["start"])) > 8.0


def _analyze_coverage_and_islands(
    y: np.ndarray,
    sr: int,
    segments: list[dict[str, Any]],
    hop_sec: float = 0.02,
) -> tuple[list[tuple[float, float, bool, bool]], float, set[int]]:
    """Detect uncovered active vocal islands and identify quiet Pass-1 segments.

    Returns ``(island_specs, p95_db, quiet_orig_idxs)`` where each island spec is
    ``(g0, g1, left_is_split, right_is_split)`` so internal valley-split boundaries
    can enforce half-open ownership without duplicate-acceptance zones.
    """
    times, rms_db = compute_rms_envelope(y, sr, hop_sec=hop_sec)
    if len(times) == 0:
        return [], -20.0, set()

    p95_db = estimate_p95_db(rms_db)
    active_thresh = adaptive_active_thresh(rms_db, floor_db=-36.0, drop_db=15.0)
    seg_silence_thresh = p95_db - 24.0

    n_frames = len(times)
    covered = np.zeros(n_frames, dtype=bool)
    quiet_orig_idxs: set[int] = set()

    for idx_s, seg in enumerate(segments):
        txt = str(seg.get("text") or "")
        lp = _opt_float(seg.get("avg_logprob"))
        nsp = _opt_float(seg.get("no_speech_prob"))
        if is_hallucination_text(txt, avg_logprob=lp, no_speech_prob=nsp, is_orig=True):
            continue
        if _is_low_lp_long_garbage(seg):
            continue
        s0, s1 = float(seg["start"]), float(seg["end"])
        f0 = frame_at(s0, n_frames, hop_sec=hop_sec)
        f1 = min(n_frames, frame_at(s1, n_frames, hop_sec=hop_sec) + 1)
        if f1 <= f0:
            continue
        if float(np.percentile(rms_db[f0:f1], 90)) < seg_silence_thresh:
            quiet_orig_idxs.add(idx_s)
            continue
        words = seg.get("words") or [{"start": s0, "end": s1}]
        for w in words:
            ws = frame_at(float(w["start"]) - 0.35, n_frames, hop_sec=hop_sec)
            we = min(n_frames, frame_at(float(w["end"]) + 0.35, n_frames, hop_sec=hop_sec) + 1)
            covered[ws:we] = True

    active = (rms_db >= active_thresh) & (~covered)

    # Morphological closing: bridge brief gaps <= 1.2s.
    bridge_frames = int(round(1.2 / hop_sec))
    idx = np.flatnonzero(active)
    if len(idx) == 0:
        return [], p95_db, quiet_orig_idxs

    raw_islands: list[tuple[float, float]] = []
    run_start = int(idx[0])
    run_prev = int(idx[0])
    active_count = 1
    for k_raw in idx[1:]:
        k = int(k_raw)
        if k - run_prev <= bridge_frames:
            run_prev = k
            active_count += 1
        else:
            t0 = float(times[run_start])
            t1 = float(times[run_prev])
            if active_count * hop_sec >= 1.4 and (t1 - t0) >= 1.8:
                raw_islands.append((t0, t1))
            run_start = k
            run_prev = k
            active_count = 1
    t0 = float(times[run_start])
    t1 = float(times[run_prev])
    if active_count * hop_sec >= 1.4 and (t1 - t0) >= 1.8:
        raw_islands.append((t0, t1))

    # Split islands >26s at quietest internal RMS dip with overlap=0.0 so split
    # boundaries are exact and enforce half-open ownership.
    island_specs: list[tuple[float, float, bool, bool]] = []
    for a, b in raw_islands:
        parts = split_spans_at_valleys([(a, b)], rms_db, times, max_span=26.0, overlap=0.0, hop_sec=hop_sec)
        for p_idx, (ga, gb) in enumerate(parts):
            island_specs.append((ga, gb, p_idx > 0, p_idx < len(parts) - 1))

    return island_specs, p95_db, quiet_orig_idxs


def find_uncovered_vocal_islands(
    y: np.ndarray,
    sr: int,
    segments: list[dict[str, Any]],
    hop_sec: float = 0.02,
) -> tuple[list[tuple[float, float]], float]:
    specs, p95_db, _ = _analyze_coverage_and_islands(y, sr, segments, hop_sec=hop_sec)
    return [(g0, g1) for g0, g1, _, _ in specs], p95_db


def _load_asr_dict(asr_path: Path) -> dict[str, Any]:
    data = read_json(asr_path)
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        raise ValueError(
            f"Invalid ASR JSON in {asr_path}: expected a JSON object with a 'segments' list "
            f"(got {type(data).__name__})."
        )
    return data


def _seg_overlap(a: dict[str, Any], b: dict[str, Any]) -> float:
    return max(0.0, min(float(a["end"]), float(b["end"])) - max(float(a["start"]), float(b["start"])))


def _recompute_mean_word_prob(segments: list[dict[str, Any]]) -> float:
    probs: list[float] = []
    for s in segments:
        for w in (s.get("words") or []):
            raw_p = w.get("prob") if "prob" in w else w.get("probability")
            p = _opt_float(raw_p)
            if p is not None:
                probs.append(p)
    return round(sum(probs) / len(probs), 3) if probs else 0.0


def setup_d_drive_env(proj_dir: Path) -> None:
    if os.name != "nt":
        return
    _lcs_setup_d_drive_env(proj_dir)


def process_chapter_paths(
    model: Any,
    ch: str,
    wav_path: Path,
    asr_path: Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    data = _load_asr_dict(asr_path)
    if data.get("gap_recovery_applied") and not force:
        print(f"[SKIP] {ch}: gap recovery already applied.", flush=True)
        return {"chapter": ch, "skipped": True, "recovered_segs": 0}

    y, sr = load_mono_16k(wav_path, allow_resample=True)
    dur = len(y) / float(sr) if sr > 0 else 0.0

    raw_segs = data["segments"]
    # On --force, strip prior recovered_gap entries so re-runs never compound duplicates.
    orig_segs = [s for s in raw_segs if not s.get("recovered_gap")] if force else list(raw_segs)

    island_specs, p95_db, quiet_orig_idxs = _analyze_coverage_and_islands(y, sr, orig_segs)

    new_segs: list[dict[str, Any]] = []
    recovered_log: list[dict[str, Any]] = []

    if island_specs:
        print(
            f"[GAP] {ch}: {len(island_specs)} uncovered vocal island(s): "
            f"{[(round(a, 1), round(b, 1)) for a, b, _, _ in island_specs]}",
            flush=True,
        )
        for g0, g1, left_is_split, right_is_split in island_specs:
            pad_start = max(0.0, g0 - 0.4)
            pad_end = min(dur, g1 + 0.4)
            clip = y[int(round(pad_start * sr)) : int(round(pad_end * sr))]
            if len(clip) < int(sr * 0.5):
                continue

            # Half-open ownership at internal valley-split points eliminates 0.60s duplicate zones.
            own_lo = g0 if left_is_split else (g0 - 0.35)
            own_hi = g1 if right_is_split else (g1 + 0.25)

            segs_iter, _ = model.transcribe(
                clip,
                language="ja",
                beam_size=5,
                vad_filter=False,
                word_timestamps=True,
                condition_on_previous_text=False,
            )
            island_texts: list[str] = []
            for s in segs_iter:
                txt = s.text.strip()
                lp = float(s.avg_logprob)
                nsp = float(s.no_speech_prob)
                if is_hallucination_text(txt, avg_logprob=lp, no_speech_prob=nsp, is_orig=False):
                    continue
                words = []
                for w in (s.words or []):
                    ws = round(min(dur, max(0.0, float(w.start) + pad_start)), 3)
                    we = round(min(dur, max(ws, float(w.end) + pad_start)), 3)
                    mid = 0.5 * (ws + we)
                    in_bounds = (mid >= own_lo) and ((mid < own_hi) if right_is_split else (mid <= own_hi))
                    if in_bounds:
                        words.append({
                            "start": ws,
                            "end": we,
                            "word": w.word,
                            "prob": round(float(w.probability), 3),
                        })
                if not words:
                    continue
                seg_txt = "".join(w["word"] for w in words).strip()
                if not seg_txt or is_hallucination_text(seg_txt, avg_logprob=lp, no_speech_prob=nsp, is_orig=False):
                    continue
                seg_obj = {
                    "start": words[0]["start"],
                    "end": words[-1]["end"],
                    "text": seg_txt,
                    "avg_logprob": round(lp, 3),
                    "no_speech_prob": round(nsp, 3),
                    "words": words,
                    "recovered_gap": True,
                }
                new_segs.append(seg_obj)
                island_texts.append(f"[{seg_obj['start']:.1f}-{seg_obj['end']:.1f}] {seg_txt}")
            recovered_log.append({
                "island": [round(g0, 2), round(g1, 2)],
                "recovered_count": len(island_texts),
                "texts": island_texts,
            })
            if island_texts:
                print(f"   -> recovered ({g0:.1f}-{g1:.1f}s): " + " | ".join(island_texts), flush=True)

    # Run consistent safe hallucination cleanup even when islands == [].
    kept_orig: list[tuple[int, dict[str, Any]]] = []
    dropped_orig = 0
    for idx_s, s in enumerate(orig_segs):
        lp = _opt_float(s.get("avg_logprob"))
        nsp = _opt_float(s.get("no_speech_prob"))
        if is_hallucination_text(str(s.get("text") or ""), avg_logprob=lp, no_speech_prob=nsp, is_orig=True):
            dropped_orig += 1
            continue
        if _is_low_lp_long_garbage(s):
            dropped_orig += 1
            continue
        kept_orig.append((idx_s, s))

    # Deduplicate new_segs against prior new_segs and non-quiet orig_segs;
    # drop quiet orig_segs that are replaced by newly recovered speech.
    dedup_new: list[dict[str, Any]] = []
    replaced_quiet_idxs: set[int] = set()
    for seg in new_segs:
        seg_dur = max(1e-6, float(seg["end"]) - float(seg["start"]))
        if any(_seg_overlap(seg, prev) > 0.5 * seg_dur for prev in dedup_new):
            continue
        overlaps_active_orig = False
        quiet_hits: list[int] = []
        for orig_idx, osg in kept_orig:
            ov = _seg_overlap(seg, osg)
            if ov <= 0.0:
                continue
            if orig_idx in quiet_orig_idxs:
                orig_dur = max(1e-6, float(osg["end"]) - float(osg["start"]))
                if ov > 0.15 or ov > 0.25 * min(seg_dur, orig_dur):
                    quiet_hits.append(orig_idx)
            else:
                if ov > 0.5 * seg_dur:
                    overlaps_active_orig = True
                    break
        if overlaps_active_orig:
            continue
        replaced_quiet_idxs.update(quiet_hits)
        dedup_new.append(seg)

    merged = [s for idx_s, s in kept_orig if idx_s not in replaced_quiet_idxs]
    merged.extend(dedup_new)
    merged.sort(key=lambda x: (float(x["start"]), float(x["end"])))

    data["segments"] = merged
    data["segment_count"] = len(merged)
    data["word_count"] = sum(len(s.get("words") or []) for s in merged)
    data["mean_word_prob"] = _recompute_mean_word_prob(merged)
    data["gap_recovery_applied"] = True
    data["recovered_gaps"] = recovered_log

    atomic_write_json(asr_path, data)
    if not island_specs:
        print(
            f"[CLEAN] {ch}: 0 uncovered vocal islands (p95={p95_db:.1f} dB, cleaned={dropped_orig}).",
            flush=True,
        )
    return {
        "chapter": ch,
        "islands": len(island_specs),
        "recovered_segs": len(dedup_new),
        "cleaned_orig": dropped_orig,
        "replaced_quiet": len(replaced_quiet_idxs),
    }


def _has_asr_jsons(d: Path) -> bool:
    return d.is_dir() and any(not p.name.endswith("_raw_asr.json") for p in d.glob("*_asr.json"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 1.5 vocal-island gap recovery for song ASR JSONs.")
    ap.add_argument("--proj-dir", type=Path, required=True, help="Concert project directory")
    ap.add_argument("--vocals-dir", type=Path, default=None, help="Defaults to <proj>/audio/vocals_16k")
    ap.add_argument("--asr-dir", type=Path, default=None, help="Defaults to <proj>/align/asr (fallback <proj>/asr)")
    ap.add_argument("--chapters", type=str, default=None, help="Comma-separated chapter IDs (default: all *_asr.json in asr-dir)")
    ap.add_argument("--device", default="cpu", help="faster-whisper device (cpu or cuda)")
    ap.add_argument("--compute-type", default=None, help="Defaults to int8 on cpu, float16 on cuda")
    ap.add_argument("--cpu-threads", type=int, default=8)
    ap.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=(os.name == "nt"),
        help="Use locally cached Whisper model only (default: True on Windows; pass --no-local-files-only to allow download)",
    )
    ap.add_argument("--force", action="store_true", help="Re-run even if gap_recovery_applied is already True")
    ap.add_argument("extra_chapters", nargs="*", help="Optional positional chapter IDs")
    args = ap.parse_args()

    proj = args.proj_dir.resolve()
    setup_d_drive_env(proj)

    vocals_dir = args.vocals_dir or (proj / "audio" / "vocals_16k")
    if args.asr_dir is not None:
        asr_dir = args.asr_dir
    else:
        align_asr = proj / "align" / "asr"
        legacy_asr = proj / "asr"
        if _has_asr_jsons(align_asr):
            asr_dir = align_asr
        elif _has_asr_jsons(legacy_asr):
            asr_dir = legacy_asr
        elif align_asr.exists():
            asr_dir = align_asr
        elif legacy_asr.exists():
            asr_dir = legacy_asr
        else:
            asr_dir = align_asr

    explicit_targets = bool(args.chapters or args.extra_chapters)
    if explicit_targets:
        raw_list = [c.strip() for c in (args.chapters or "").split(",") if c.strip()] + list(args.extra_chapters)
        target_chs = list(dict.fromkeys(cid for c in raw_list if (cid := normalize_chapter_id(c))))
    else:
        target_chs = sorted(
            p.name[: -len("_asr.json")]
            for p in asr_dir.glob("*_asr.json")
            if not p.name.endswith("_raw_asr.json")
        )

    if not target_chs:
        if explicit_targets:
            print("[ERROR] No valid chapter IDs parsed from --chapters / positional args.", file=sys.stderr, flush=True)
            return 1
        print(f"[DONE] No *_asr.json found in {asr_dir}.", flush=True)
        return 0

    pending: list[tuple[str, Path, Path]] = []
    missing_targets: list[str] = []
    for ch in target_chs:
        asr_p = asr_dir / f"{ch}_asr.json"
        wav_p = vocals_dir / f"{ch}_vocals.wav"
        if not asr_p.exists() or not wav_p.exists():
            miss_name = asr_p.name if not asr_p.exists() else wav_p.name
            print(f"[MISS] {ch}: missing {miss_name}.", file=sys.stderr if explicit_targets else sys.stdout, flush=True)
            missing_targets.append(f"{ch} ({miss_name})")
            continue
        # Validate schema upfront so malformed JSON fails cleanly before loading Whisper.
        data = _load_asr_dict(asr_p)
        if not args.force and data.get("gap_recovery_applied"):
            print(f"[SKIP] {ch}: gap recovery already applied.", flush=True)
            continue
        pending.append((ch, wav_p, asr_p))

    if explicit_targets and missing_targets:
        print(
            f"[ERROR] Missing required inputs for explicit chapter target(s): {', '.join(missing_targets)}",
            file=sys.stderr,
            flush=True,
        )
        return 1

    if not pending:
        print("[DONE] All target chapters already gap-recovered.", flush=True)
        return 0

    from faster_whisper import WhisperModel

    t0 = time.perf_counter()
    ctype = args.compute_type or ("float16" if args.device == "cuda" else "int8")
    print(
        f"[INIT] Loading faster-whisper large-v3-turbo ({args.device}/{ctype}) "
        f"for gap recovery on {len(pending)} chapter(s)...",
        flush=True,
    )
    model_kwargs: dict[str, Any] = {
        "device": args.device,
        "compute_type": ctype,
        "local_files_only": args.local_files_only,
    }
    if args.device == "cpu":
        model_kwargs.update({"cpu_threads": args.cpu_threads, "num_workers": 1})
    model = WhisperModel("large-v3-turbo", **model_kwargs)
    summary = [process_chapter_paths(model, ch, wav_p, asr_p, force=args.force) for ch, wav_p, asr_p in pending]
    total_rec = sum(s.get("recovered_segs", 0) for s in summary)
    print(f"[DONE] Gap recovery finished in {time.perf_counter() - t0:.1f}s; recovered {total_rec} segments.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
