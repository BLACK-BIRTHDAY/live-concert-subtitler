#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Segmented Click-Track LRC Pre-Screener (ffsubsync-style ±1 FFT + 3-point Whisper verify).

Contract 4A:
  Separated `audio/vocals_16k/{ch_id}_vocals.wav` is REQUIRED for `fast_lrc_eligible=True`.
  Fast-LRC skips full-song CPU Whisper ASR + Stage 1.5 gap recovery — NOT Stage 1.2 vocal
  separation. Optional `audio/chapters_16k/{ch_id}.wav` is also loaded when available to
  compute a guitar/instrumental bleed mask so heavy-rock solos do not false-reject Gate 4.

Upgrades the legacy |live_dur - studio_dur| < 5s gate so click-track / program-track live songs
with cut intros (e.g., KiLLKiSS -55s intro) or extended outros/applause/solos still qualify to
skip full-song CPU Whisper ASR + Stage 1.5 in pure-local mode, while strictly rejecting free-tempo,
mid-song cuts, dramatic inserted silences, or live extra choruses:

  1. 5ms Global Offset Discovery (zero new deps, borrowed from smacke/ffsubsync):
     Builds 20ms RMS vocal-activity mask vs LRC sung-span mask, encodes both as ±1, and runs
     `np.fft.rfft` cross-correlation across all in-bounds lags (arbitrary intro cut / outro ext).
  2. Front / Mid / Back 3x15s Whisper Phonetic Verification (~2.5s CPU per song):
     Locks global offset via MID probe (iterating all FFT candidates + song midpoint), then
     verifies EARLY & LATE vocal segments at `lrc_t + anchor_off`.
  3. 4 Hard Acceptance Gates:
     - Gate 1: 3/3 (early/mid/late) phonetic matches with `sim >= 0.55`.
     - Gate 2: Tight click-track lock (`spread <= 0.60s` AND `std <= 0.30s` by default).
     - Gate 3: Entire shifted LRC vocal span lies within `[-1.5, live_dur + 1.5]` (no cut verses).
     - Gate 4 (REQUIRED separated `vocals_16k` WAV + optional raw bleed mask): active vocal RMS at
       both opening & closing shifted LRC anchors, and no continuous >=8s active vocal block
       outside the shifted LRC span.
"""

from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from lcs_common import (
    TOOL_ROOT,
    atomic_write_json,
    find_first_existing,
    is_song_chapter,
    load_manifest,
    meta_duration,
    normalize_chapter_id,
    read_json,
    resolve_dual_day_candidates,
    setup_d_drive_env,
)
from lib_lrc import parse_lrc, resolve_lrc_path
from lib_phonetic import (
    is_hallucination,
    simplify_romaji,
    to_ph as _lib_to_ph,
    tokenize_segment_phonetics,
)
from lib_rms import (
    adaptive_active_thresh,
    compute_bleed_mask,
    compute_rms_envelope,
    estimate_p95_db,
    frame_at,
    load_mono_16k,
)


def setup_env(proj_dir: Path) -> None:
    setup_d_drive_env(proj_dir, extra={"TEMP": str(proj_dir / "tmp" / "fast_lrc"), "TMP": str(proj_dir / "tmp" / "fast_lrc"), "TMPDIR": str(proj_dir / "tmp" / "fast_lrc")})


def parse_lrc_lines(lrc_path: Path) -> list[tuple[float, str]]:
    """Parse LRC preserving blank phrase-end markers and filtering bilingual ZH duplicates."""
    return parse_lrc(lrc_path, keep_blank_markers=True, dedup_bilingual=True)


def build_phonetic_fn():
    """Compatibility helper returning the canonical shared phonetic normalizer."""
    return _lib_to_ph


def compute_rms_db(
    y: np.ndarray,
    sr: int,
    hop_sec: float = 0.02,
    win_sec: float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    return compute_rms_envelope(y, sr=sr, hop_sec=hop_sec, win_sec=win_sec)


def compute_active_mask(
    rms_db: np.ndarray,
    bleed_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    p95_db = estimate_p95_db(rms_db)
    active_thresh = adaptive_active_thresh(rms_db, floor_db=-36.0, drop_db=15.0)
    active = rms_db >= active_thresh
    if bleed_mask is not None and len(bleed_mask) > 0:
        n = min(len(active), len(bleed_mask))
        active = active.copy()
        active[:n] &= ~np.asarray(bleed_mask[:n], dtype=bool)
    return active, active_thresh, p95_db


def build_lrc_mask(
    entries: list[tuple[float, str]],
    hop_sec: float = 0.02,
) -> tuple[np.ndarray, float, float]:
    """Build binary singing activity mask strictly across the LRC vocal span [lrc_start, lrc_end_est].

    Honors blank end-of-phrase timestamp markers ``(ts, "")`` when present in ``entries``.
    """
    lyric_indices = [i for i, (_, txt) in enumerate(entries) if txt.strip()]
    if not lyric_indices:
        return np.zeros(0, dtype=np.float64), 0.0, 0.0

    first_i = lyric_indices[0]
    last_i = lyric_indices[-1]
    lrc_start = entries[first_i][0]
    last_txt = entries[last_i][1].strip()
    last_dur = max(2.0, min(6.0, len(last_txt) * 0.22))
    # Honor trailing blank phrase-end marker right after the last lyric if present
    if last_i + 1 < len(entries) and not entries[last_i + 1][1].strip():
        marker_dur = entries[last_i + 1][0] - entries[last_i][0]
        if 0.5 <= marker_dur <= 10.0:
            last_dur = marker_dur
    lrc_end_est = entries[last_i][0] + last_dur

    n_sub = max(1, int(math.ceil((lrc_end_est - lrc_start) / hop_sec)) + 1)
    mask = np.zeros(n_sub, dtype=np.float64)
    for pos, i in enumerate(lyric_indices):
        t0, txt = entries[i]
        est_dur = max(1.6, min(6.5, len(txt.strip()) * 0.22))
        if i + 1 < len(entries):
            # entries[i + 1] may be either a blank end-of-phrase marker or the next lyric
            t1 = min(entries[i + 1][0], t0 + est_dur)
        else:
            t1 = t0 + last_dur
        if t1 <= t0:
            t1 = t0 + 0.5
        f0 = max(0, int((t0 - lrc_start) / hop_sec))
        f1 = min(n_sub, int(math.ceil((t1 - lrc_start) / hop_sec)))
        mask[f0:f1] = 1.0
    return mask, lrc_start, lrc_end_est


def fft_estimate_offsets(
    active_mask: np.ndarray,
    hop_sec: float,
    entries: list[tuple[float, str]],
    live_dur: float,
    top_k: int = 3,
    min_sep_sec: float = 8.0,
) -> list[tuple[float, float]]:
    """ffsubsync-style ±1 FFT cross-correlation over all valid in-bounds lags (ms runtime)."""
    lyric_entries = [(t, txt) for t, txt in entries if txt.strip()]
    if not lyric_entries:
        return []
    sub_mask, lrc_start, _ = build_lrc_mask(entries, hop_sec=hop_sec)
    lrc_last_ts = lyric_entries[-1][0]
    n_ref = len(active_mask)
    n_sub = len(sub_mask)
    if n_ref < 50 or n_sub < 50:
        return []

    # lag * hop_sec == lrc_start + offset_sec
    lag_min = int(math.floor(-1.5 / hop_sec))
    lag_max = int(math.ceil((live_dur + 1.5 - (lrc_last_ts - lrc_start)) / hop_sec))
    if lag_max < lag_min:
        return []

    # Size fft_len generously so negative lag_min and large lag_max NEVER circularly alias ref_vec
    min_fft_len = max(
        n_ref + n_sub - 1,
        n_ref + abs(lag_min) + 1,
        max(0, lag_max) + n_sub + 1,
    )
    fft_len = 1 << (min_fft_len - 1).bit_length()

    ref_vec = 2.0 * active_mask.astype(np.float64) - 1.0
    sub_vec = 2.0 * sub_mask - 1.0
    corr = np.fft.irfft(np.fft.rfft(ref_vec, fft_len) * np.conj(np.fft.rfft(sub_vec, fft_len)), fft_len)

    lags = np.arange(lag_min, lag_max + 1, dtype=np.int64)
    idx = np.mod(lags, fft_len)
    scores = corr[idx] / float(n_sub)

    min_sep_frames = max(1, int(round(min_sep_sec / hop_sec)))
    order = np.argsort(scores)[::-1]
    peaks: list[tuple[float, float]] = []
    chosen_lags: list[int] = []
    for pos in order:
        lg = int(lags[pos])
        if any(abs(lg - prev) < min_sep_frames for prev in chosen_lags):
            continue
        chosen_lags.append(lg)
        off_sec = lg * hop_sec - lrc_start
        peaks.append((round(float(off_sec), 3), round(float(scores[pos]), 4)))
        if len(peaks) >= top_k:
            break
    return peaks


def check_vocal_rms_completeness(
    active_mask: np.ndarray,
    hop_sec: float,
    entries: list[tuple[float, str]],
    med_off: float,
    live_dur: float,
    bleed_mask: np.ndarray | None = None,
    win_sec: float = 0.04,
) -> tuple[bool, str]:
    """Gate 4 (on separated vocals + bleed mask): verify opening/closing vocals and no >=8s extra vocals."""
    lyric_entries = [(t, txt) for t, txt in entries if txt.strip()]
    if not lyric_entries:
        return False, "empty_lrc"

    n = len(active_mask)
    if n == 0:
        return False, "empty_audio"

    eff_active = np.asarray(active_mask, dtype=bool).copy()
    if bleed_mask is not None and len(bleed_mask) > 0:
        bn = min(n, len(bleed_mask))
        eff_active[:bn] &= ~np.asarray(bleed_mask[:bn], dtype=bool)

    def active_sec(t0: float, t1: float) -> float:
        lo_t = max(0.0, t0)
        hi_t = min(live_dur, t1)
        if hi_t <= lo_t:
            return 0.0
        f0 = frame_at(lo_t, n, hop_sec=hop_sec, win_sec=win_sec)
        f1 = min(n, frame_at(hi_t, n, hop_sec=hop_sec, win_sec=win_sec) + 1)
        if f1 <= f0:
            return 0.0
        return float(np.sum(eff_active[f0:f1])) * hop_sec

    open_start = lyric_entries[0][0] + med_off
    open_end = lyric_entries[min(3, len(lyric_entries) - 1)][0] + med_off + 4.0
    close_start = lyric_entries[max(0, len(lyric_entries) - 4)][0] + med_off - 0.5
    close_end = lyric_entries[-1][0] + med_off + 5.0
    if active_sec(open_start - 0.5, open_end) < 0.8:
        return False, "missing_opening_vocals"
    if active_sec(close_start, close_end) < 0.8:
        return False, "missing_closing_vocals"

    # Reject if a sustained >=8s vocal island exists completely outside shifted LRC span (extra live chorus/singalong)
    span_lo_t = max(0.0, open_start - 4.0)
    span_hi_t = min(live_dur, lyric_entries[-1][0] + med_off + 6.5)
    span_lo = frame_at(span_lo_t, n, hop_sec=hop_sec, win_sec=win_sec) if span_lo_t > 0.0 else 0
    span_hi = min(n, frame_at(span_hi_t, n, hop_sec=hop_sec, win_sec=win_sec) + 1)
    outside = eff_active.copy()
    outside[span_lo:span_hi] = False
    idx = np.flatnonzero(outside)
    if len(idx) > 0:
        bridge = max(1, int(round(1.2 / hop_sec)))
        run_s = run_p = int(idx[0])
        act = 1
        for k in idx[1:]:
            ki = int(k)
            if ki - run_p <= bridge:
                run_p = ki
                act += 1
            else:
                if (run_p - run_s) * hop_sec >= 8.0 and act * hop_sec >= 5.0:
                    return False, f"extra_outside_vocals_{run_s * hop_sec:.1f}-{run_p * hop_sec:.1f}s"
                run_s = run_p = ki
                act = 1
        if (run_p - run_s) * hop_sec >= 8.0 and act * hop_sec >= 5.0:
            return False, f"extra_outside_vocals_{run_s * hop_sec:.1f}-{run_p * hop_sec:.1f}s"
    return True, "ok"


def best_subseq_match(
    query: str,
    target_chars: str,
    target_times: list[float],
) -> tuple[float, float | None]:
    """Banded LCS similarity & prefix-compensated onset time between query and probe ASR stream."""
    if len(query) < 5 or len(target_chars) < 5:
        return 0.0, None
    n, m = len(query), len(target_chars)
    best_sim = 0.0
    best_t: float | None = None
    win = int(round(n * 1.25)) + 4
    step = max(1, n // 6)

    for i in range(0, max(1, m - n // 2), step):
        seg = target_chars[i : min(m, i + win)]
        sm = SequenceMatcher(None, query, seg, autojunk=False)
        sim = sm.ratio()
        if sim <= best_sim:
            continue
        blocks = [b for b in sm.get_matching_blocks() if b.size >= 2]
        if not blocks:
            # Never update best_sim without valid blocks (prevents retaining stale best_t)
            continue
        first_b = blocks[0]
        idx_first = min(m - 1, i + first_b.b)
        t_first = target_times[idx_first]
        if first_b.a > 0:
            last_b = blocks[-1]
            idx_last = min(m - 1, i + last_b.b + last_b.size - 1)
            span_q = (last_b.a + last_b.size - 1) - first_b.a
            if span_q >= 2 and idx_last > idx_first and target_times[idx_last] > t_first:
                sec_per_char = (target_times[idx_last] - t_first) / float(span_q)
                sec_per_char = max(0.04, min(0.35, sec_per_char))
            else:
                seg_end_idx = min(m - 1, i + len(seg) - 1)
                if seg_end_idx > i and target_times[seg_end_idx] > target_times[i]:
                    sec_per_char = (target_times[seg_end_idx] - target_times[i]) / float(seg_end_idx - i)
                    sec_per_char = max(0.04, min(0.35, sec_per_char))
                else:
                    sec_per_char = 0.12
            est_t = max(0.0, t_first - first_b.a * sec_per_char)
        else:
            est_t = t_first
        best_sim = sim
        best_t = est_t
    return best_sim, best_t


def transcribe_probe_slice(
    model,
    y: np.ndarray,
    sr: int,
    live_center: float,
    to_ph=_lib_to_ph,
    win_sec: float = 15.0,
    *,
    target_phonetics: list[str] | None = None,
    allowed_phrases: list[str] | None = None,
) -> tuple[float, float, str, list[float]]:
    dur = len(y) / float(sr)
    t0 = max(0.0, live_center - 3.0)
    t1 = min(dur, t0 + win_sec)
    if (t1 - t0) < min(win_sec, dur) - 0.5:
        t0 = max(0.0, t1 - win_sec)
    clip = y[int(round(t0 * sr)) : int(round(t1 * sr))]
    if len(clip) < sr * 3.0:
        return t0, t1, "", []

    segs_iter, _ = model.transcribe(
        clip,
        language="ja",
        beam_size=5,
        vad_filter=False,
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    chars: list[str] = []
    ctimes: list[float] = []
    for s in segs_iter:
        seg_txt = (getattr(s, "text", "") or "").strip()
        avg_lp = getattr(s, "avg_logprob", None)
        no_sp = getattr(s, "no_speech_prob", None)
        if is_hallucination(
            seg_txt,
            avg_logprob=avg_lp,
            no_speech_prob=no_sp,
            allowed_phrases=allowed_phrases,
            target_phonetics=target_phonetics,
        ):
            continue
        ph_chars = tokenize_segment_phonetics(
            seg_txt,
            getattr(s, "words", None),
            time_offset=t0,
            max_t=t1,
        )
        for pc in ph_chars:
            chars.append(pc.char)
            ctimes.append(pc.start)
    return t0, t1, "".join(chars), ctimes


def probe_window(
    model,
    y: np.ndarray,
    sr: int,
    entries: list[tuple[float, str]],
    live_center: float,
    lrc_lo: float,
    lrc_hi: float,
    to_ph=_lib_to_ph,
    *,
    win_sec: float = 15.0,
    min_sim: float = 0.55,
    live_dur: float | None = None,
    prior_off: float | None = None,
    target_phonetics: list[str] | None = None,
    allowed_phrases: list[str] | None = None,
) -> dict[str, Any]:
    t0, t1, stream_str, ctimes = transcribe_probe_slice(
        model,
        y,
        sr,
        live_center,
        to_ph,
        win_sec=win_sec,
        target_phonetics=target_phonetics,
        allowed_phrases=allowed_phrases,
    )
    if len(stream_str) < 12:
        return {
            "ok": False,
            "reason": "low_asr_chars",
            "asr_chars": len(stream_str),
            "live_win": [round(t0, 2), round(t1, 2)],
        }

    dur = live_dur if live_dur is not None else (len(y) / float(sr))
    lrc_first, lrc_last = entries[0][0], entries[-1][0]
    best: dict[str, Any] = {
        "ok": False,
        "sim": 0.0,
        "offset_sec": None,
        "lrc_ts": None,
        "line": "",
        "live_win": [round(t0, 2), round(t1, 2)],
    }
    best_rank = -1e9
    matched_offs: list[tuple[float, float]] = []
    for lts, ltxt in entries:
        if not (lrc_lo <= lts <= lrc_hi):
            continue
        q = to_ph(ltxt)
        if len(q) < 6:
            continue
        sim, mt = best_subseq_match(q, stream_str, ctimes)
        if mt is None:
            continue
        cand_off = mt - lts
        if (lrc_first + cand_off) < -1.5 or (lrc_last + cand_off) > (dur + 1.5):
            continue
        if sim >= min_sim:
            matched_offs.append((sim, cand_off))
        tie_pen = (0.0015 * min(abs(cand_off - prior_off), 40.0)) if prior_off is not None else 0.0
        rank = sim - tie_pen
        if rank > best_rank:
            best_rank = rank
            best = {
                "ok": sim >= min_sim,
                "sim": round(sim, 3),
                "offset_sec": round(cand_off, 3),
                "lrc_ts": round(lts, 3),
                "matched_ts": round(mt, 3),
                "line": ltxt[:40],
                "live_win": [round(t0, 2), round(t1, 2)],
            }
    # Average out single-line human LRC tapping jitter (+/-0.4s) using in-window consensus median
    if best.get("ok") and len(matched_offs) >= 2:
        anchor = float(best["offset_sec"])
        cluster = [o for _, o in matched_offs if abs(o - anchor) <= 1.5]
        if len(cluster) >= 2:
            best["offset_sec"] = round(float(np.median(cluster)), 3)
            best["window_matched_lines"] = len(cluster)
    return best


def pick_anchor_lines(entries: list[tuple[float, str]], to_ph=_lib_to_ph) -> tuple[float, float, float]:
    n = len(entries)
    early_t = next((t for t, txt in entries[: min(6, n)] if len(to_ph(txt)) >= 8), entries[min(1, n - 1)][0])
    late_t = next((t for t, txt in reversed(entries[max(0, n - 6) :]) if len(to_ph(txt)) >= 8), entries[max(0, n - 3)][0])
    mid_idx = n // 2
    mid_t = next(
        (entries[idx][0] for idx in range(max(1, mid_idx - 2), min(n - 1, mid_idx + 3)) if len(to_ph(entries[idx][1])) >= 8),
        entries[mid_idx][0],
    )
    return early_t, mid_t, late_t


def evaluate_chapter(
    model,
    ch_id: str,
    slug: str,
    y: np.ndarray,
    sr: int,
    entries: list[tuple[float, str]],
    to_ph=_lib_to_ph,
    *,
    using_vocals_wav: bool,
    live_dur: float,
    studio_dur: float | None = None,
    bleed_mask: np.ndarray | None = None,
    raw_y: np.ndarray | None = None,
    raw_sr: int | None = None,
    max_offset_spread: float = 0.60,
    max_offset_std: float = 0.30,
    min_sim: float = 0.55,
) -> dict[str, Any]:
    dur_diff = round(live_dur - studio_dur, 2) if studio_dur is not None else None
    base: dict[str, Any] = {
        "chapter_id": ch_id,
        "slug": slug,
        "live_dur": round(live_dur, 2),
        "studio_dur": round(studio_dur, 2) if studio_dur is not None else None,
        "dur_diff_sec": dur_diff,
        "using_vocals_wav": using_vocals_wav,
        "bleed_mask_applied": False,
        "fast_lrc_eligible": False,
        "mode": "full_match" if (dur_diff is not None and abs(dur_diff) < 5.0) else "segmented_click_track",
        "median_offset_sec": None,
        "offset_spread_sec": None,
        "offset_std_sec": None,
        "rms_gate_applied": using_vocals_wav,
        "rms_gate_passed": None,
        "reason": None,
        "reject_reason": None,
    }

    def _reject(msg: str) -> dict[str, Any]:
        base["fast_lrc_eligible"] = False
        base["reason"] = msg
        base["reject_reason"] = msg
        return base

    # Contract 4A: separated vocals_16k WAV is strictly required (never silently skip Gate 4!)
    if not using_vocals_wav:
        base["rms_gate_applied"] = False
        base["rms_gate_passed"] = False
        return _reject("missing_vocals_wav")

    lyric_entries = [(t, txt.strip()) for t, txt in entries if txt and txt.strip()]
    # P0 fix: check length BEFORE indexing lyric_entries[0][0], lyric_entries[-1][0]
    if len(lyric_entries) < 6:
        return _reject("too_few_lrc_lines")

    lrc_first, lrc_last = lyric_entries[0][0], lyric_entries[-1][0]
    lrc_vocal_span = lrc_last - lrc_first
    if live_dur < lrc_vocal_span - 8.0:
        return _reject(f"live_shorter_than_lrc_vocal_span ({live_dur:.1f}s < {lrc_vocal_span:.1f}s)")

    # Guarantee audio is truncated to live_dur so post-song MC never leaks into Gate 4 or late_probe
    max_samples = max(0, int(round(live_dur * sr)))
    if max_samples > 0 and len(y) > max_samples:
        y = y[:max_samples]

    hop_sec = 0.02
    _, rms_db = compute_rms_envelope(y, sr, hop_sec=hop_sec)
    if bleed_mask is None and raw_y is not None and len(raw_y) > 0:
        r_sr = raw_sr or sr
        max_raw_samples = max(0, int(round(live_dur * r_sr)))
        ry_trim = raw_y[:max_raw_samples] if max_raw_samples > 0 and len(raw_y) > max_raw_samples else raw_y
        _, raw_db = compute_rms_envelope(ry_trim, r_sr, hop_sec=hop_sec)
        bleed_mask = compute_bleed_mask(rms_db, raw_db)
    base["bleed_mask_applied"] = bleed_mask is not None

    active_mask, _, _ = compute_active_mask(rms_db, bleed_mask=bleed_mask)
    fft_peaks = fft_estimate_offsets(active_mask, hop_sec, entries, live_dur, top_k=3)
    base["fft_candidates"] = [{"offset_sec": o, "score": s} for o, s in fft_peaks]

    target_phrases = [txt for _, txt in lyric_entries]
    target_phonetics = [ph for ph in (to_ph(txt) for txt in target_phrases) if ph]

    early_lrc, mid_lrc, late_lrc = pick_anchor_lines(lyric_entries, to_ph)

    # Step 1: MID discovery probe — iterate ALL distinct FFT peak candidates + song midpoint,
    # each using its OWN prior_off (never slicing [:2] which killed c_half).
    mid_candidates: list[tuple[float, float | None]] = []
    if fft_peaks:
        for off_cand, _ in fft_peaks:
            c_cand = max(5.0, min(max(5.0, live_dur - 12.0), mid_lrc + off_cand))
            if all(abs(c_cand - existing_c) >= 6.0 for existing_c, _ in mid_candidates):
                mid_candidates.append((c_cand, off_cand))
    else:
        c0 = max(5.0, min(max(5.0, live_dur - 12.0), mid_lrc))
        mid_candidates.append((c0, 0.0))

    c_half = live_dur * 0.50
    if all(abs(c_half - existing_c) >= 6.0 for existing_c, _ in mid_candidates):
        mid_candidates.append((c_half, None))

    mid_probe: dict[str, Any] = {"ok": False, "reason": "no_mid_probe"}
    for mc, cand_prior in mid_candidates:
        cand = probe_window(
            model,
            y,
            sr,
            lyric_entries,
            mc,
            lrc_lo=lrc_first,
            lrc_hi=lrc_last,
            to_ph=to_ph,
            win_sec=16.0,
            min_sim=min_sim,
            live_dur=live_dur,
            prior_off=cand_prior,
            target_phonetics=target_phonetics,
            allowed_phrases=target_phrases,
        )
        if cand.get("sim", 0.0) > mid_probe.get("sim", -1.0):
            mid_probe = cand
        if mid_probe.get("ok"):
            break

    if not mid_probe.get("ok") or mid_probe.get("offset_sec") is None:
        base["probes"] = [mid_probe]
        return _reject(f"mid_probe_failed ({mid_probe.get('reason') or mid_probe.get('sim')})")

    anchor_off = float(mid_probe["offset_sec"])
    if (lrc_first + anchor_off) < -1.5 or (lrc_last + anchor_off) > (live_dur + 1.5):
        base["probes"] = [mid_probe]
        return _reject("shifted_lrc_out_of_bounds")

    # Step 2: Verify EARLY and LATE segments strictly around anchor_off
    early_live = max(0.0, min(max(0.0, live_dur - 8.0), early_lrc + anchor_off))
    late_live = max(0.0, min(max(0.0, live_dur - 8.0), late_lrc + anchor_off))
    early_probe = probe_window(
        model,
        y,
        sr,
        lyric_entries,
        early_live,
        lrc_lo=max(lrc_first, early_lrc - 4.0),
        lrc_hi=min(lrc_last, early_lrc + 12.0),
        to_ph=to_ph,
        win_sec=15.0,
        min_sim=min_sim,
        live_dur=live_dur,
        prior_off=anchor_off,
        target_phonetics=target_phonetics,
        allowed_phrases=target_phrases,
    )
    late_probe = probe_window(
        model,
        y,
        sr,
        lyric_entries,
        late_live,
        lrc_lo=max(lrc_first, late_lrc - 8.0),
        lrc_hi=min(lrc_last, late_lrc + 10.0),
        to_ph=to_ph,
        win_sec=15.0,
        min_sim=min_sim,
        live_dur=live_dur,
        prior_off=anchor_off,
        target_phonetics=target_phonetics,
        allowed_phrases=target_phrases,
    )
    probes = [early_probe, mid_probe, late_probe]
    base["probes"] = probes

    offs = [float(pr["offset_sec"]) for pr in probes if pr.get("ok") and pr.get("offset_sec") is not None]
    if len(offs) < 3:
        return _reject(f"only_{len(offs)}_of_3_probes_matched")

    spread = round(max(offs) - min(offs), 3)
    std = round(float(np.std(offs)), 3)
    med_off = round(sorted(offs)[1], 3)
    base["median_offset_sec"] = med_off
    base["offset_spread_sec"] = spread
    base["offset_std_sec"] = std
    base["intro_delta_sec"] = med_off

    if spread > max_offset_spread or std > max_offset_std:
        return _reject(f"tempo_or_cut_drift (spread={spread}s, std={std}s)")

    if (lrc_first + med_off) < -1.5 or (lrc_last + med_off) > (live_dur + 1.5):
        return _reject("shifted_lrc_out_of_bounds")

    # Gate 4: REQUIRED vocal RMS completeness (bleed-masked)
    rms_ok, rms_reason = check_vocal_rms_completeness(
        active_mask,
        hop_sec,
        lyric_entries,
        med_off,
        live_dur,
        bleed_mask=bleed_mask,
    )
    base["rms_gate_passed"] = rms_ok
    if not rms_ok:
        return _reject(f"rms_gate_failed ({rms_reason})")

    base["fast_lrc_eligible"] = True
    return base


def main() -> int:
    p = argparse.ArgumentParser(description="FFT-seeded front/mid/back click-track LRC pre-screener (Contract 4A: vocals_16k required).")
    p.add_argument("--proj-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--setlist", type=Path, default=None)
    p.add_argument("--lrc-dir", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--chapters", type=str, default=None, help="Optional comma-separated chapter IDs")
    p.add_argument("--max-dur-diff", type=float, default=120.0, help="Relaxed total duration-diff ceiling (default 120s for intro cuts / outro solos)")
    p.add_argument("--max-offset-spread", type=float, default=0.60, help="Max allowed early/mid/late offset spread in seconds (default 0.60s to absorb community LRC tap jitter)")
    p.add_argument("--max-offset-std", type=float, default=0.30, help="Max allowed early/mid/late offset std in seconds (default 0.30s)")
    p.add_argument("--cpu-threads", type=int, default=4)
    args = p.parse_args()

    proj = args.proj_dir.resolve()
    setup_env(proj)

    manifest, _ = load_manifest(proj, explicit=args.manifest)
    setlist_p = args.setlist or find_first_existing(resolve_dual_day_candidates(proj, ["research/setlist.json"]))
    setlist = read_json(setlist_p) if (setlist_p is not None and setlist_p.exists()) else {}
    studio_by_slug = {
        str(s["slug"]): float(s["studio_duration_sec"])
        for s in setlist.get("songs", [])
        if s.get("slug") and s.get("studio_duration_sec")
    }
    out_json = args.out_json or (proj / "align" / "fast_lrc_report.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)

    want_raw = {c.strip() for c in args.chapters.split(",") if c.strip()} if args.chapters else None
    want_norm = {normalize_chapter_id(c) for c in want_raw} if want_raw is not None else None

    candidates: list[tuple[str, str, Path, float, float | None, Path, Path]] = []
    skipped: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []

    for ch in manifest.get("chapters", []):
        raw_cid = str(ch.get("chapter_id") or ch.get("id") or "").strip()
        ch_id = normalize_chapter_id(raw_cid) or raw_cid
        if want_raw is not None and raw_cid not in want_raw and ch_id not in want_norm:
            continue
        if not is_song_chapter(ch):
            continue
        slug = str(ch.get("slug") or "")
        lrc_p = resolve_lrc_path(proj, ch_id, ch_meta=ch, slug=slug, lrc_dir=args.lrc_dir)
        tail_trim = ch.get("tail_trim_sec")
        live_dur = float(tail_trim) if (tail_trim is not None and float(tail_trim) > 0) else meta_duration(ch)
        st_dur = studio_by_slug.get(slug)
        if lrc_p is None:
            skipped.append({"chapter_id": ch_id, "slug": slug, "reason": "no_lrc"})
            continue
        if st_dur is not None and abs(live_dur - st_dur) > args.max_dur_diff:
            skipped.append({
                "chapter_id": ch_id,
                "slug": slug,
                "reason": f"dur_diff={round(live_dur - st_dur, 2)}s > {args.max_dur_diff}s",
            })
            continue

        voc_p = proj / "audio" / "vocals_16k" / f"{ch_id}_vocals.wav"
        if not voc_p.exists() and raw_cid != ch_id:
            alt_voc = proj / "audio" / "vocals_16k" / f"{raw_cid}_vocals.wav"
            if alt_voc.exists():
                voc_p = alt_voc
        raw_p = proj / "audio" / "chapters_16k" / f"{ch_id}.wav"
        if not raw_p.exists() and raw_cid != ch_id:
            alt_raw = proj / "audio" / "chapters_16k" / f"{raw_cid}.wav"
            if alt_raw.exists():
                raw_p = alt_raw

        using_voc = voc_p.exists() and voc_p.stat().st_size > 1024
        if not using_voc:
            # Contract 4A: missing vocals_16k -> explicit ineligible result (never skip Gate 4)
            dur_diff = round(live_dur - st_dur, 2) if st_dur is not None else None
            res_missing = {
                "chapter_id": ch_id,
                "slug": slug,
                "live_dur": round(live_dur, 2),
                "studio_dur": round(st_dur, 2) if st_dur is not None else None,
                "dur_diff_sec": dur_diff,
                "using_vocals_wav": False,
                "bleed_mask_applied": False,
                "fast_lrc_eligible": False,
                "mode": "full_match" if (dur_diff is not None and abs(dur_diff) < 5.0) else "segmented_click_track",
                "median_offset_sec": None,
                "offset_spread_sec": None,
                "offset_std_sec": None,
                "rms_gate_applied": False,
                "rms_gate_passed": False,
                "reason": "missing_vocals_wav",
                "reject_reason": "missing_vocals_wav",
            }
            results.append(res_missing)
            skipped.append({"chapter_id": ch_id, "slug": slug, "reason": "missing_vocals_wav"})
            print(
                f"[fast-lrc] {ch_id} {slug or lrc_p.stem:24s} | eligible=False | "
                f"mode={res_missing['mode']:21s} | off=None | spread=None | reason=missing_vocals_wav",
                flush=True,
            )
            continue

        candidates.append((ch_id, slug, lrc_p, live_dur, st_dur, voc_p, raw_p))

    t0 = time.perf_counter()
    if candidates:
        from faster_whisper import WhisperModel

        model = WhisperModel(
            "large-v3-turbo",
            device="cpu",
            compute_type="int8",
            cpu_threads=args.cpu_threads,
            num_workers=1,
            local_files_only=True,
        )
        for ch_id, slug, lrc_p, live_dur, st_dur, voc_p, raw_p in candidates:
            y, sr = load_mono_16k(voc_p)
            eff_dur = min(live_dur, len(y) / float(sr)) if live_dur > 0 else (len(y) / float(sr))
            # P1 fix: truncate y BEFORE evaluate_chapter so post-song MC never leaks into Gate 4 / late_probe
            y = y[: int(round(eff_dur * sr))]

            raw_y = None
            raw_sr = None
            if raw_p.exists() and raw_p.stat().st_size > 1024:
                raw_y, raw_sr = load_mono_16k(raw_p)
                raw_y = raw_y[: int(round(eff_dur * raw_sr))]

            entries = parse_lrc_lines(lrc_p)
            res = evaluate_chapter(
                model,
                ch_id,
                slug,
                y,
                sr,
                entries,
                _lib_to_ph,
                using_vocals_wav=True,
                live_dur=eff_dur,
                studio_dur=st_dur,
                raw_y=raw_y,
                raw_sr=raw_sr,
                max_offset_spread=args.max_offset_spread,
                max_offset_std=args.max_offset_std,
            )
            results.append(res)
            print(
                f"[fast-lrc] {ch_id} {slug or lrc_p.stem:24s} | eligible={str(res['fast_lrc_eligible']):5s} | "
                f"mode={res['mode']:21s} | off={res['median_offset_sec']} | spread={res['offset_spread_sec']} | "
                f"bleed={res['bleed_mask_applied']} | reason={res['reject_reason'] or 'PASS'}",
                flush=True,
            )

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "eligible_chapters": [r["chapter_id"] for r in results if r.get("fast_lrc_eligible")],
        "evaluated": results,
        "skipped_need_full_sep": skipped,
    }
    atomic_write_json(out_json, report)
    print(f"[fast-lrc] Done in {report['elapsed_sec']}s | eligible={report['eligible_chapters']} -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
