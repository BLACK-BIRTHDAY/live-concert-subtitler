#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared 20ms RMS envelope, bleed masking, silence audit & valley-splitting math.

Standardizes audio loading (16kHz mono float32), centered-frame indexing
(eliminating the +20ms 1-frame shift), guitar/instrumental bleed masking,
adaptive thresholds, span silence metrics, and guaranteed-terminating RMS
valley splitting.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

TARGET_SR: int = 16000
SILENCE_FLOOR_DB: float = -120.0


def load_mono_16k(
    path: Path | str,
    *,
    allow_resample: bool = True,
) -> tuple[np.ndarray, int]:
    """Load an audio file as 16kHz mono ``float32`` via ``soundfile``.

    Multi-channel audio is averaged to mono. If ``sr != 16000``, raises
    ``ValueError`` when ``allow_resample=False``; otherwise logs a warning to
    ``sys.stderr`` and resamples (polyphase via ``scipy.signal`` if installed,
    else deterministic linear interpolation via ``numpy.interp``).
    """
    import soundfile as sf

    p = Path(path)
    y, sr = sf.read(str(p), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1, dtype=np.float32)
    else:
        y = np.asarray(y, dtype=np.float32)

    sr_int = int(sr)
    if sr_int != TARGET_SR:
        if not allow_resample:
            raise ValueError(
                f"Expected {TARGET_SR} Hz audio for {p}, got {sr_int} Hz "
                "(pass allow_resample=True to resample)."
            )
        print(
            f"[lib_rms] WARNING: Resampling {p.name} from {sr_int} Hz to {TARGET_SR} Hz.",
            file=sys.stderr,
        )
        if len(y) == 0:
            return y, TARGET_SR
        try:
            from scipy.signal import resample_poly  # type: ignore[import-not-found]

            g = math.gcd(TARGET_SR, sr_int)
            y = resample_poly(y, TARGET_SR // g, sr_int // g).astype(np.float32, copy=False)
        except Exception:
            n_out = max(1, int(round(len(y) * (TARGET_SR / float(sr_int)))))
            x_old = np.linspace(0.0, 1.0, num=len(y), endpoint=False, dtype=np.float64)
            x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False, dtype=np.float64)
            y = np.interp(x_new, x_old, y.astype(np.float64)).astype(np.float32)
        return y, TARGET_SR
    return y, sr_int


def compute_rms_envelope(
    y: np.ndarray,
    sr: int = TARGET_SR,
    hop_sec: float = 0.02,
    win_sec: float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized dB RMS envelope with centered frame timestamps.

    Returns ``(times, rms_db)`` as ``float32`` arrays where
    ``times = (starts + win * 0.5) / sr``.
    """
    if sr <= 0:
        raise ValueError(f"sr must be > 0, got {sr}")
    if hop_sec <= 0.0 or win_sec <= 0.0:
        raise ValueError(f"hop_sec and win_sec must be > 0, got {hop_sec}, {win_sec}")

    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1, dtype=np.float32)
    if len(arr) == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    hop = max(1, int(round(sr * hop_sec)))
    win = max(hop, int(round(sr * win_sec)))
    n_frames = max(1, (len(arr) - win) // hop + 1)

    cs = np.concatenate(([0.0], np.cumsum(arr.astype(np.float64) ** 2)))
    starts = np.arange(n_frames, dtype=np.int64) * hop
    ends = np.minimum(starts + win, len(arr))
    mean_sq = (cs[ends] - cs[starts]) / np.maximum(1, ends - starts)
    rms_db = (10.0 * np.log10(np.maximum(mean_sq, 0.0) + 1e-12)).astype(np.float32)
    times = ((starts + win * 0.5) / float(sr)).astype(np.float32)
    return times, rms_db


def frame_at(
    t: float,
    n_frames: int,
    hop_sec: float = 0.02,
    win_sec: float = 0.04,
) -> int:
    """Map timestamp ``t`` (seconds) to the nearest centered RMS frame index.

    Inverts ``times[k] = k * hop_sec + win_sec * 0.5`` and clamps to
    ``[0, n_frames - 1]``, eliminating the systematic 1-frame (+20ms) shift.
    """
    if n_frames <= 0:
        return 0
    if hop_sec <= 0.0:
        raise ValueError(f"hop_sec must be > 0, got {hop_sec}")
    idx = int(round((float(t) - win_sec * 0.5) / hop_sec))
    return max(0, min(n_frames - 1, idx))


def compute_bleed_mask(
    voc_db: np.ndarray,
    raw_db: np.ndarray | None,
    diff_thresh_db: float = -14.0,
    raw_thresh_db: float = -20.0,
) -> np.ndarray:
    """Identify instrumental/guitar bleed frames in separated vocal stems.

    Marks frames where raw mix is loud (``raw_db > raw_thresh_db``) while the
    vocal stem sits far below the raw mix (``voc_db - raw_db < diff_thresh_db``).
    """
    n = len(voc_db)
    mask = np.zeros(n, dtype=bool)
    if raw_db is None or n == 0 or len(raw_db) == 0:
        return mask
    rn = min(n, len(raw_db))
    raw_sl = np.asarray(raw_db[:rn], dtype=np.float32)
    voc_sl = np.asarray(voc_db[:rn], dtype=np.float32)
    mask[:rn] = (raw_sl > raw_thresh_db) & ((voc_sl - raw_sl) < diff_thresh_db)
    return mask


def estimate_p95_db(
    rms_db: np.ndarray,
    *,
    quiet_floor_db: float = -55.0,
    fallback_db: float = -20.0,
) -> float:
    """Estimate the 95th-percentile non-silent level in dB."""
    if len(rms_db) == 0:
        return float(fallback_db)
    non_silent = rms_db[rms_db > quiet_floor_db]
    return float(np.percentile(non_silent, 95)) if len(non_silent) > 20 else float(fallback_db)


def adaptive_silence_thresh(
    rms_db: np.ndarray,
    *,
    floor_db: float = -42.0,
    ceil_db: float = -30.0,
    drop_db: float = 18.0,
) -> float:
    """Compute an adaptive silence threshold clamped to ``[floor_db, ceil_db]``."""
    p95 = estimate_p95_db(rms_db)
    return float(min(ceil_db, max(floor_db, p95 - drop_db)))


def adaptive_active_thresh(
    rms_db: np.ndarray,
    *,
    floor_db: float = -36.0,
    drop_db: float = 15.0,
) -> float:
    """Compute an adaptive active-vocal threshold floored at ``floor_db``."""
    p95 = estimate_p95_db(rms_db)
    return float(max(floor_db, p95 - drop_db))


def span_silence_metrics(
    rms_db: np.ndarray,
    times: np.ndarray,
    t0: float,
    t1: float,
    db_thresh: float = -40.0,
    bleed_mask: np.ndarray | None = None,
    hop_sec: float = 0.02,
) -> dict[str, float]:
    """Compute vocal activity and silence metrics over ``[t0, t1]``.

    Any frame flagged in ``bleed_mask`` is treated as inactive/silent
    (effective level floored to ``SILENCE_FLOOR_DB``).

    Returns a dict with keys:
        ``silent_ratio``, ``lead_silent``, ``trail_silent``,
        ``max_internal_gap``, ``p90_db``, ``mean_db``.
    """
    dur = max(0.0, float(t1) - float(t0))
    n = len(rms_db)
    if n == 0 or len(times) == 0:
        return {
            "silent_ratio": 1.0,
            "lead_silent": dur,
            "trail_silent": dur,
            "max_internal_gap": dur,
            "p90_db": SILENCE_FLOOR_DB,
            "mean_db": SILENCE_FLOOR_DB,
        }

    half_hop = 0.5 * hop_sec
    f0 = int(np.searchsorted(times, float(t0) - half_hop, side="left"))
    f1 = int(np.searchsorted(times, float(t1) + half_hop, side="right"))
    f0 = max(0, min(n - 1, f0))
    f1 = max(f0 + 1, min(n, f1))

    sl = np.asarray(rms_db[f0:f1], dtype=np.float64)
    active = sl >= db_thresh
    eff_sl = sl
    if bleed_mask is not None:
        bm = np.asarray(bleed_mask[f0:f1], dtype=bool)
        if len(bm) == len(sl):
            active = active & (~bm)
            eff_sl = np.where(bm, SILENCE_FLOOR_DB, sl)

    silent_ratio = float(np.mean(~active))
    p90_db = float(np.percentile(eff_sl, 90))
    mean_db = float(np.mean(eff_sl))

    active_idx = np.flatnonzero(active)
    if len(active_idx) == 0:
        return {
            "silent_ratio": silent_ratio,
            "lead_silent": dur,
            "trail_silent": dur,
            "max_internal_gap": dur,
            "p90_db": p90_db,
            "mean_db": mean_db,
        }

    first_a = int(active_idx[0])
    last_a = int(active_idx[-1])
    lead_silent = float(first_a * hop_sec)
    trail_silent = float((len(sl) - 1 - last_a) * hop_sec)

    if last_a <= first_a + 1:
        max_internal_gap = 0.0
    else:
        interior_silent = ~active[first_a : last_a + 1]
        if not np.any(interior_silent):
            max_internal_gap = 0.0
        else:
            padded = np.concatenate(([False], interior_silent, [False]))
            diff = np.diff(padded.astype(np.int8))
            starts = np.flatnonzero(diff == 1)
            ends = np.flatnonzero(diff == -1)
            max_internal_gap = float(np.max(ends - starts) * hop_sec)

    return {
        "silent_ratio": silent_ratio,
        "lead_silent": lead_silent,
        "trail_silent": trail_silent,
        "max_internal_gap": max_internal_gap,
        "p90_db": p90_db,
        "mean_db": mean_db,
    }


def split_spans_at_valleys(
    spans: list[tuple[float, float]],
    rms_db: np.ndarray,
    times: np.ndarray,
    *,
    max_span: float = 10.0,
    overlap: float = 0.15,
    hop_sec: float = 0.02,
) -> list[tuple[float, float]]:
    """Recursively split long audio spans at their quietest internal RMS dip.

    Enforces ``max_span >= max(2.0, 4.0 * overlap + 0.5)`` so every split is
    mathematically guaranteed to shrink both halves and terminate cleanly.
    """
    if overlap < 0.0:
        raise ValueError(f"overlap must be >= 0, got {overlap}")
    min_allowed = max(2.0, 4.0 * overlap + 0.5)
    if max_span < min_allowed:
        raise ValueError(
            f"max_span ({max_span}) must be >= {min_allowed:.2f} "
            "(max(2.0, 4.0 * overlap + 0.5)) to prevent infinite split loops."
        )
    if hop_sec <= 0.0:
        raise ValueError(f"hop_sec must be > 0, got {hop_sec}")

    n = min(len(rms_db), len(times))
    out: list[tuple[float, float]] = []
    stack: list[tuple[float, float]] = [(float(a), float(b)) for a, b in reversed(spans) if float(b) > float(a)]

    while stack:
        g0, g1 = stack.pop()
        cur_len = g1 - g0
        if cur_len <= max_span:
            out.append((g0, g1))
            continue

        lo = g0 + 0.35 * cur_len
        hi = g0 + 0.65 * cur_len
        cut = 0.5 * (g0 + g1)
        if n > 0:
            i_lo = int(np.searchsorted(times[:n], lo, side="left"))
            i_hi = int(np.searchsorted(times[:n], hi, side="right"))
            if i_hi > i_lo:
                dip_i = i_lo + int(np.argmin(rms_db[i_lo:i_hi]))
                cand = float(times[dip_i])
                if lo <= cand <= hi:
                    cut = cand

        left = (g0, min(g1, cut + overlap))
        right = (max(g0, cut - overlap), g1)
        # Defensive progress guard in case of extreme floating-point edge values.
        if (left[1] - left[0]) >= cur_len - 1e-6 or (right[1] - right[0]) >= cur_len - 1e-6:
            cut = 0.5 * (g0 + g1)
            left = (g0, min(g1, cut + overlap))
            right = (max(g0, cut - overlap), g1)

        stack.append(right)
        stack.append(left)

    return out


__all__ = [
    "TARGET_SR",
    "SILENCE_FLOOR_DB",
    "load_mono_16k",
    "compute_rms_envelope",
    "frame_at",
    "compute_bleed_mask",
    "estimate_p95_db",
    "adaptive_silence_thresh",
    "adaptive_active_thresh",
    "span_silence_metrics",
    "split_spans_at_valleys",
]
