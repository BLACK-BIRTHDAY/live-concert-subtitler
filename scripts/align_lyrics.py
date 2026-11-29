#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Stage 2: Phonetic DP + Local LRC Tiebreak + 20ms Vocal RMS Refinement + Deep Self-Audit.

Reads (supports both single-day and dual-day shared parent layouts):
  - <proj>/audio/manifest.json                        (or <proj>/manifest.json / --manifest)
  - <proj>/translations/[songs/]chXX_bilingual.json   (prefers `sung_ja`!; dual-day parent fallback)
  - <proj>/align/asr/chXX_asr.json                    (or --asr-dir / <proj>/asr / colab_out/asr)
  - <proj>/align/asr/chXX_raw_asr.json                (optional dual raw-audio ASR supplement)
  - <proj>/research/lrc/<slug|chXX>.lrc               (or --lrc-dir / dual-day parent / library LRC)
  - <proj>/audio/vocals_16k/chXX_vocals.wav           (isolated 16kHz mono vocals)
  - <proj>/audio/chapters_16k/chXX.wav                (optional raw mix for guitar-bleed mask & SFX)
  - <proj>/align/live_overrides.json                  (optional verified live overrides / omissions / splits / extra hype)
  - <proj>/align/fast_lrc_report.json                 (optional Contract 4A fast-LRC report)

Writes (EXCLUSIVELY under <proj>/align/):
  - <proj>/align/chXX_aligned.json
  - <proj>/align/alignment_report.json
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from lcs_common import (
    TOOL_ROOT,
    atomic_write_json,
    chapter_num_from_id,
    find_first_existing,
    find_manifest_path,
    is_song_chapter,
    load_manifest,
    meta_abs_start,
    meta_duration,
    normalize_chapter_id,
    read_json,
    resolve_dual_day_candidates,
    setup_d_drive_env,
)
from lib_lrc import parse_lrc as parse_lrc_entries, resolve_lrc_path
from lib_phonetic import (
    FURIGANA_RE,
    HALLUCINATION_RE,
    is_hallucination,
    is_hallucination_text,
    is_repetitive_garbage,
    simplify_romaji,
    text_to_phonetic,
    to_phonetic,
    tokenize_segment_phonetics,
)
from lib_rms import (
    SILENCE_FLOOR_DB,
    adaptive_silence_thresh,
    compute_bleed_mask,
    compute_rms_envelope,
    estimate_p95_db,
    frame_at as rms_frame_at,
    load_mono_16k,
    span_silence_metrics,
)

BASE_DIR = Path.cwd()
MANIFEST_PATH = BASE_DIR / "audio" / "manifest.json"
TRANS_DIR = BASE_DIR / "translations"
LRC_DIR = BASE_DIR / "research" / "lrc"
VOCALS_DIR = BASE_DIR / "audio" / "vocals_16k"
RAW_DIR = BASE_DIR / "audio" / "chapters_16k"
RECOVERED_ASR_DIR = BASE_DIR / "align" / "asr"
OUT_DIR = BASE_DIR / "align"
OVERRIDES_PATH = OUT_DIR / "live_overrides.json"

EXPLICIT_MANIFEST: Path | None = None
EXPLICIT_ASR_DIR: Path | None = None
EXPLICIT_TRANS_DIR: Path | None = None
EXPLICIT_LRC_DIR: Path | None = None

MASTER_DURATION_SEC = 7200.0
MASTER_MAX_CS = 7200.0
CONCERT_TITLE = "LIVE CONCERT"


def configure_project(
    proj_dir: Path,
    *,
    manifest_path: Path | None = None,
    asr_dir: Path | None = None,
    trans_dir: Path | None = None,
    lrc_dir: Path | None = None,
) -> None:
    global BASE_DIR, MANIFEST_PATH, TRANS_DIR, LRC_DIR, VOCALS_DIR, RAW_DIR
    global RECOVERED_ASR_DIR, OUT_DIR, OVERRIDES_PATH
    global EXPLICIT_MANIFEST, EXPLICIT_ASR_DIR, EXPLICIT_TRANS_DIR, EXPLICIT_LRC_DIR
    global MASTER_DURATION_SEC, MASTER_MAX_CS, CONCERT_TITLE

    BASE_DIR = proj_dir.resolve()
    tmp_align = BASE_DIR / "tmp" / "align"
    setup_d_drive_env(
        BASE_DIR,
        extra={
            "TEMP": str(tmp_align),
            "TMP": str(tmp_align),
            "TMPDIR": str(tmp_align),
        },
    )
    (BASE_DIR / "align").mkdir(parents=True, exist_ok=True)

    EXPLICIT_MANIFEST = manifest_path.resolve() if manifest_path is not None else None
    EXPLICIT_ASR_DIR = asr_dir.resolve() if asr_dir is not None else None
    EXPLICIT_TRANS_DIR = trans_dir.resolve() if trans_dir is not None else None
    EXPLICIT_LRC_DIR = lrc_dir.resolve() if lrc_dir is not None else None

    MANIFEST_PATH = find_manifest_path(BASE_DIR, explicit=EXPLICIT_MANIFEST)
    TRANS_DIR = EXPLICIT_TRANS_DIR or (BASE_DIR / "translations")
    LRC_DIR = EXPLICIT_LRC_DIR or (BASE_DIR / "research" / "lrc")
    VOCALS_DIR = BASE_DIR / "audio" / "vocals_16k"
    RAW_DIR = BASE_DIR / "audio" / "chapters_16k"
    RECOVERED_ASR_DIR = EXPLICIT_ASR_DIR or (BASE_DIR / "align" / "asr")
    OUT_DIR = BASE_DIR / "align"
    OVERRIDES_PATH = OUT_DIR / "live_overrides.json"

    if MANIFEST_PATH.exists():
        m = read_json(MANIFEST_PATH)
        CONCERT_TITLE = str(m.get("concert") or BASE_DIR.name)
        dur = m.get("master_duration_sec")
        if not dur:
            chs = m.get("chapters") or []
            if chs:
                dur = max(
                    (
                        float(c["end_sec"])
                        if c.get("end_sec") is not None
                        else (meta_abs_start(c) + meta_duration(c))
                    )
                    for c in chs
                )
        if dur and float(dur) > 0:
            MASTER_DURATION_SEC = float(dur)
            MASTER_MAX_CS = math.floor(MASTER_DURATION_SEC * 100.0) / 100.0


def resolve_bilingual_path(ch_id: str, slug: str = "") -> Path | None:
    """Resolve chXX_bilingual.json across explicit --trans-dir, single-day, and dual-day layouts."""
    norm_id = normalize_chapter_id(ch_id)
    stems = [ch_id]
    if norm_id and norm_id not in stems:
        stems.append(norm_id)
    if slug and slug not in stems:
        stems.append(slug)

    cands: list[Path] = []
    if EXPLICIT_TRANS_DIR is not None:
        for st in stems:
            cands.append(EXPLICIT_TRANS_DIR / f"{st}_bilingual.json")
            cands.append(EXPLICIT_TRANS_DIR / "songs" / f"{st}_bilingual.json")
    rel_list = [f"translations/{st}_bilingual.json" for st in stems]
    cands.extend(resolve_dual_day_candidates(BASE_DIR, rel_list))
    return find_first_existing(cands)


def resolve_asr_path(ch_id: str, suffix: str = "_asr.json") -> Path | None:
    """Resolve ASR JSON across explicit --asr-dir, align/asr, asr, and colab_out/asr."""
    norm_id = normalize_chapter_id(ch_id)
    ids = [ch_id]
    if norm_id and norm_id not in ids:
        ids.append(norm_id)

    search_dirs: list[Path] = []
    if EXPLICIT_ASR_DIR is not None:
        search_dirs.append(EXPLICIT_ASR_DIR)
    else:
        search_dirs.extend([
            BASE_DIR / "align" / "asr",
            BASE_DIR / "asr",
            BASE_DIR / "colab_out" / "asr",
        ])

    cands = [d / f"{cid}{suffix}" for d in search_dirs for cid in ids]
    return find_first_existing(cands)


# ---------------------------------------------------------------------------
# Phonetic Substitution Matrix (float64 for drift-free semi-global DP)
# ---------------------------------------------------------------------------
def _build_sub_matrix() -> np.ndarray:
    mat = np.full((26, 26), -1.3, dtype=np.float64)
    for i in range(26):
        mat[i, i] = 2.0
    vowels = [ord(c) - 97 for c in "aeiou"]
    for a in vowels:
        for b in vowels:
            if a != b:
                mat[a, b] = 0.25
    near_pairs = [
        ("k", "g"), ("t", "d"), ("s", "z"), ("p", "b"),
        ("h", "b"), ("h", "p"), ("m", "n"), ("r", "d"),
        ("r", "n"), ("y", "i"), ("w", "u"), ("g", "n"),
        ("t", "s"), ("d", "z"), ("t", "z"), ("s", "h"),
    ]
    for ca, cb in near_pairs:
        a, b = ord(ca) - 97, ord(cb) - 97
        mat[a, b] = max(mat[a, b], 0.75)
        mat[b, a] = max(mat[b, a], 0.75)
    return mat


SUB_MAT = _build_sub_matrix()
GAP_PENALTY = 1.0


def str_to_idx(s: str) -> np.ndarray:
    return np.frombuffer(s.encode("ascii"), dtype=np.uint8) - 97


# ---------------------------------------------------------------------------
# Vocal 20ms RMS Envelope & Acoustic Audit Primitives (backed by lib_rms)
# ---------------------------------------------------------------------------
@dataclass
class VocalEnvelope:
    times: np.ndarray
    rms_db: np.ndarray
    hop_sec: float
    duration: float
    p95_db: float
    active_thresh: float
    onset_thresh: float
    silence_thresh: float
    bleed_mask: np.ndarray | None = None
    win_sec: float = 0.04

    def frame_at(self, t: float) -> int:
        return rms_frame_at(t, len(self.rms_db), hop_sec=self.hop_sec, win_sec=self.win_sec)

    def effective_db_slice(self, f0: int, f1: int, *, reject_bleed: bool = True) -> np.ndarray:
        sl = self.rms_db[f0:f1]
        if reject_bleed and self.bleed_mask is not None and len(sl) > 0:
            bm = self.bleed_mask[f0:f1]
            if len(bm) == len(sl):
                return np.where(bm, SILENCE_FLOOR_DB, sl)
        return sl

    def active_slice(self, f0: int, f1: int, thresh: float, *, reject_bleed: bool = True) -> np.ndarray:
        act = self.rms_db[f0:f1] >= thresh
        if reject_bleed and self.bleed_mask is not None and len(act) > 0:
            bm = self.bleed_mask[f0:f1]
            if len(bm) == len(act):
                return act & (~bm)
        return act

    def is_frame_active(self, f: int, thresh: float, *, reject_bleed: bool = True) -> bool:
        if len(self.rms_db) == 0:
            return False
        idx = max(0, min(len(self.rms_db) - 1, f))
        if reject_bleed and self.bleed_mask is not None and idx < len(self.bleed_mask) and self.bleed_mask[idx]:
            return False
        return bool(self.rms_db[idx] >= thresh)

    def slice_db(self, t0: float, t1: float, *, reject_bleed: bool = True) -> np.ndarray:
        f0 = self.frame_at(t0)
        f1 = max(f0 + 1, self.frame_at(t1) + 1)
        return self.effective_db_slice(f0, f1, reject_bleed=reject_bleed)

    def p90_db(self, t0: float, t1: float, *, reject_bleed: bool = True) -> float:
        sl = self.slice_db(t0, t1, reject_bleed=reject_bleed)
        return float(np.percentile(sl, 90)) if len(sl) > 0 else SILENCE_FLOOR_DB

    def silent_ratio(self, t0: float, t1: float, db_thresh: float | None = None, *, reject_bleed: bool = True) -> float:
        thr = min(-45.0, self.silence_thresh - 4.0) if db_thresh is None else db_thresh
        sl = self.slice_db(t0, t1, reject_bleed=reject_bleed)
        return float(np.mean(sl < thr)) if len(sl) > 0 else 1.0

    def lead_trail_internal_silence(
        self,
        t0: float,
        t1: float,
        db_thresh: float | None = None,
        *,
        reject_bleed: bool = True,
    ) -> tuple[float, float, float]:
        thr = self.silence_thresh if db_thresh is None else db_thresh
        bm = self.bleed_mask if reject_bleed else None
        m = span_silence_metrics(
            self.rms_db,
            self.times,
            t0,
            t1,
            db_thresh=thr,
            bleed_mask=bm,
            hop_sec=self.hop_sec,
        )
        return m["lead_silent"], m["trail_silent"], m["max_internal_gap"]

    def max_silence_inside(
        self,
        t0: float,
        t1: float,
        db_thresh: float | None = None,
        *,
        reject_bleed: bool = True,
    ) -> float:
        thr = self.silence_thresh if db_thresh is None else db_thresh
        sl = self.slice_db(t0, t1, reject_bleed=reject_bleed)
        silent = sl < thr
        if not np.any(silent):
            return 0.0
        padded = np.concatenate(([False], silent, [False]))
        diff = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        return float(np.max(ends - starts) * self.hop_sec)

    def vocal_islands(
        self,
        t_min: float = 0.0,
        t_max: float | None = None,
        min_dur: float = 0.4,
        bridge_sec: float = 0.35,
        thresh: float | None = None,
        reject_bleed: bool = True,
    ) -> list[tuple[float, float]]:
        if t_max is None:
            t_max = self.duration
        if t_max <= t_min + 0.05 or len(self.rms_db) == 0:
            return []
        f0 = self.frame_at(t_min)
        f1 = min(len(self.rms_db), self.frame_at(t_max) + 1)
        thr = self.active_thresh if thresh is None else thresh
        active = self.active_slice(f0, f1, thr, reject_bleed=reject_bleed)
        idx = np.flatnonzero(active)
        if len(idx) == 0:
            return []
        bridge = max(1, int(round(bridge_sec / self.hop_sec)))
        out = []
        r0 = idx[0]
        prev = idx[0]
        for k in idx[1:]:
            if k - prev <= bridge:
                prev = k
            else:
                a = float(self.times[f0 + r0])
                b = float(self.times[f0 + prev])
                if b - a >= min_dur:
                    out.append((a, b))
                r0 = k
                prev = k
        a = float(self.times[f0 + r0])
        b = float(self.times[f0 + prev])
        if b - a >= min_dur:
            out.append((a, b))
        return out


def build_vocal_envelope(
    wav_path: Path,
    hop_sec: float = 0.02,
    win_sec: float = 0.04,
    raw_wav_path: Path | None = None,
    raw_audio: tuple[np.ndarray, int] | None = None,
) -> VocalEnvelope:
    y, sr = load_mono_16k(wav_path)
    dur = len(y) / float(sr) if sr > 0 else 0.0
    times, rms_db = compute_rms_envelope(y, sr=sr, hop_sec=hop_sec, win_sec=win_sec)

    bleed_mask: np.ndarray | None = None
    ry: np.ndarray | None = None
    rsr: int | None = None
    if raw_audio is not None:
        ry, rsr = raw_audio
    elif raw_wav_path is not None and raw_wav_path.exists():
        ry, rsr = load_mono_16k(raw_wav_path)

    if ry is not None and rsr is not None and len(ry) > 0:
        _, raw_db = compute_rms_envelope(ry, sr=rsr, hop_sec=hop_sec, win_sec=win_sec)
        bleed_mask = compute_bleed_mask(rms_db, raw_db, diff_thresh_db=-14.0, raw_thresh_db=-20.0)

    p95_db = estimate_p95_db(rms_db)
    active_thresh = max(p95_db - 16.0, -38.0)
    onset_thresh = max(p95_db - 13.0, -34.0)
    # Adaptive silence threshold: adapts down to -46 dB for quiet ballads and up to -36 dB for loud rock
    silence_thresh = adaptive_silence_thresh(rms_db, floor_db=-46.0, ceil_db=-36.0, drop_db=20.0)
    return VocalEnvelope(
        times=times,
        rms_db=rms_db,
        hop_sec=hop_sec,
        win_sec=win_sec,
        duration=dur,
        p95_db=p95_db,
        active_thresh=active_thresh,
        onset_thresh=onset_thresh,
        silence_thresh=silence_thresh,
        bleed_mask=bleed_mask,
    )


# ---------------------------------------------------------------------------
# Timed Phonetic Stream Construction
# ---------------------------------------------------------------------------
@dataclass
class TimedStream:
    chars: str
    idx_arr: np.ndarray
    t_start: np.ndarray
    t_end: np.ndarray
    word_id: np.ndarray
    seg_id: np.ndarray
    prob: np.ndarray
    valid_segments: list[dict[str, Any]]


def refine_word_span_with_rms(w0: float, w1: float, env: VocalEnvelope | None) -> tuple[float, float]:
    if env is None or (w1 - w0) < 0.80:
        return w0, w1
    f0 = env.frame_at(w0)
    f1 = env.frame_at(w1)
    if f1 <= f0 + 5:
        return w0, w1
    active = np.flatnonzero(env.active_slice(f0, f1 + 1, env.onset_thresh))
    if len(active) == 0:
        return w0, w1
    first_on = int(active[0])
    last_on = int(active[-1])
    n_sl = f1 - f0 + 1
    new_w0, new_w1 = w0, w1
    if first_on * env.hop_sec > 0.30:
        new_w0 = max(w0, float(env.times[f0 + first_on]) - 0.05)
    if (n_sl - 1 - last_on) * env.hop_sec > 0.40:
        new_w1 = min(w1, float(env.times[f0 + last_on]) + 0.12)
    if new_w1 <= new_w0 + 0.05:
        return w0, w1
    return new_w0, new_w1


def build_asr_stream(
    asr_data: dict[str, Any],
    env: VocalEnvelope | None,
    song_max_t: float,
    extra_segments: list[dict[str, Any]] | None = None,
    *,
    target_phonetics: list[str] | None = None,
    allowed_phrases: list[str] | None = None,
) -> TimedStream:
    chars_list: list[str] = []
    ts_list: list[float] = []
    te_list: list[float] = []
    wid_list: list[int] = []
    sid_list: list[int] = []
    prob_list: list[float] = []
    valid_segs: list[dict[str, Any]] = []

    all_segs = list(asr_data.get("segments") or [])
    if extra_segments:
        all_segs.extend(extra_segments)
        all_segs.sort(key=lambda x: (float(x["start"]), float(x["end"])))

    w_counter = 0
    for seg in all_segs:
        txt = (seg.get("text") or "").strip()
        lp = float(seg.get("avg_logprob", 0.0))
        no_sp = seg.get("no_speech_prob")
        if is_hallucination(
            txt,
            avg_logprob=lp,
            no_speech_prob=float(no_sp) if no_sp is not None else None,
            allowed_phrases=allowed_phrases,
            target_phonetics=target_phonetics,
        ):
            continue
        s0, s1 = float(seg["start"]), float(seg["end"])
        if s0 >= song_max_t:
            continue
        s1 = min(s1, song_max_t)
        if s1 <= s0:
            continue
        if lp < -2.5 or (lp < -1.8 and (s1 - s0) > 10.0):
            continue
        if env is not None and not seg.get("allow_low_rms"):
            if env.p90_db(s0, s1) < min(env.p95_db - 24.0, env.silence_thresh):
                continue

        raw_words = seg.get("words") or [{"start": s0, "end": s1, "word": txt, "probability": 0.5}]
        refined_words: list[dict[str, Any]] = []
        for w in raw_words:
            wt = str(w.get("word", "") or "")
            if not wt:
                continue
            w0, w1 = float(w["start"]), float(w["end"])
            if w0 >= song_max_t:
                continue
            w1 = min(w1, song_max_t)
            if w1 <= w0:
                w1 = min(song_max_t, w0 + 0.05)
            if not seg.get("allow_low_rms"):
                w0, w1 = refine_word_span_with_rms(w0, w1, env)
            refined_words.append(
                {
                    "word": wt,
                    "start": w0,
                    "end": w1,
                    "probability": float(w.get("probability", w.get("prob", 0.5))),
                }
            )

        if not refined_words:
            continue

        seg_idx = len(valid_segs)
        seg_char_start = len(chars_list)
        ph_chars = tokenize_segment_phonetics(txt, refined_words, time_offset=0.0, max_t=song_max_t)
        for pc in ph_chars:
            chars_list.append(pc.char)
            ts_list.append(pc.start)
            te_list.append(pc.end)
            wid_list.append(w_counter + pc.word_idx)
            sid_list.append(seg_idx)
            prob_list.append(pc.prob)
        w_counter += len(refined_words)

        seg_char_end = len(chars_list)
        if seg_char_end > seg_char_start:
            valid_segs.append(
                {
                    "seg_idx": seg_idx,
                    "start": s0,
                    "end": s1,
                    "text": txt,
                    "char_start": seg_char_start,
                    "char_end": seg_char_end,
                    "recovered_gap": bool(seg.get("recovered_gap")),
                }
            )

    chars = "".join(chars_list)
    idx_arr = str_to_idx(chars) if chars else np.zeros(0, dtype=np.uint8)
    return TimedStream(
        chars=chars,
        idx_arr=idx_arr,
        t_start=np.array(ts_list, dtype=np.float64),
        t_end=np.array(te_list, dtype=np.float64),
        word_id=np.array(wid_list, dtype=np.int32),
        seg_id=np.array(sid_list, dtype=np.int32),
        prob=np.array(prob_list, dtype=np.float32),
        valid_segments=valid_segs,
    )


# ---------------------------------------------------------------------------
# Studio .lrc Parsing (backed by lib_lrc)
# ---------------------------------------------------------------------------
def parse_lrc(lrc_path: Path | None) -> tuple[list[tuple[float, float, str]], TimedStream | None]:
    if lrc_path is None or not lrc_path.exists():
        return [], None
    raw_entries = parse_lrc_entries(lrc_path, keep_blank_markers=True, dedup_bilingual=True)

    lrc_lines: list[tuple[float, float, str]] = []
    for i, (t, txt) in enumerate(raw_entries):
        if not txt:
            continue
        t_next = raw_entries[i + 1][0] if i + 1 < len(raw_entries) else t + 5.0
        t_end = min(t_next, t + 12.0)
        if t_end <= t + 0.1:
            t_end = t + 2.0
        lrc_lines.append((t, t_end, txt))

    chars_list: list[str] = []
    ts_list: list[float] = []
    te_list: list[float] = []
    wid_list: list[int] = []
    sid_list: list[int] = []
    prob_list: list[float] = []
    valid_segs: list[dict[str, Any]] = []
    for idx, (t0, t1, txt) in enumerate(lrc_lines):
        ph = to_phonetic(txt)
        if not ph:
            continue
        c0 = len(chars_list)
        dt = (t1 - t0) / len(ph)
        for ci, ch in enumerate(ph):
            chars_list.append(ch)
            ts_list.append(t0 + ci * dt)
            te_list.append(t0 + (ci + 1) * dt)
            wid_list.append(idx)
            sid_list.append(idx)
            prob_list.append(1.0)
        valid_segs.append(
            {
                "seg_idx": idx,
                "start": t0,
                "end": t1,
                "text": txt,
                "char_start": c0,
                "char_end": len(chars_list),
            }
        )

    chars = "".join(chars_list)
    if not chars:
        return lrc_lines, None
    stream = TimedStream(
        chars=chars,
        idx_arr=str_to_idx(chars),
        t_start=np.array(ts_list, dtype=np.float64),
        t_end=np.array(te_list, dtype=np.float64),
        word_id=np.array(wid_list, dtype=np.int32),
        seg_id=np.array(sid_list, dtype=np.int32),
        prob=np.array(prob_list, dtype=np.float32),
        valid_segments=valid_segs,
    )
    return lrc_lines, stream


# ---------------------------------------------------------------------------
# Vectorized Semi-Global Phonetic DP + Global Monotonic Line DP
# ---------------------------------------------------------------------------
@dataclass
class Candidate:
    i: int
    j: int
    sim: float
    t0: float
    t1: float
    mean_prob: float


def _recompute_pair_sim(q_idx: np.ndarray, t_idx: np.ndarray) -> float:
    """Exact global Needleman-Wunsch normalized similarity on a trimmed candidate slice."""
    L = len(q_idx)
    N = len(t_idx)
    if L == 0 or N == 0:
        return 0.0
    dp = np.empty((L + 1, N + 1), dtype=np.float64)
    dp[0, :] = -np.arange(N + 1, dtype=np.float64) * GAP_PENALTY
    dp[:, 0] = -np.arange(L + 1, dtype=np.float64) * GAP_PENALTY
    ramp = np.arange(N + 1, dtype=np.float64) * GAP_PENALTY
    for r in range(1, L + 1):
        prev = dp[r - 1]
        sub = SUB_MAT[q_idx[r - 1], t_idx]
        cand = np.empty(N + 1, dtype=np.float64)
        cand[0] = prev[0] - GAP_PENALTY
        cand[1:] = np.maximum(prev[1:] - GAP_PENALTY, prev[:-1] + sub)
        dp[r] = np.maximum.accumulate(cand + ramp) - ramp
    return float(dp[L, N]) / (2.0 * L)


def semi_global_candidates(
    query: str,
    stream: TimedStream,
    env: VocalEnvelope | None = None,
    min_sim: float = 0.24,
    max_peaks: int = 30,
    sub_range: tuple[int, int] | None = None,
    max_internal_silence: float = 2.6,
) -> list[Candidate]:
    L = len(query)
    if L == 0 or len(stream.chars) == 0:
        return []
    if sub_range is not None:
        s0, s1 = max(0, sub_range[0]), min(len(stream.chars), sub_range[1])
        if s1 - s0 < max(2, int(L * 0.25)):
            return []
        s_idx = stream.idx_arr[s0:s1]
        offset = s0
    else:
        s_idx = stream.idx_arr
        offset = 0

    N = len(s_idx)
    if N == 0:
        return []

    q_idx = str_to_idx(query)
    # float64 eliminates traceback precision drift on long streams (N >= 4096)
    dp = np.zeros((L + 1, N + 1), dtype=np.float64)
    ramp = np.arange(N + 1, dtype=np.float64) * GAP_PENALTY

    for r in range(1, L + 1):
        prev = dp[r - 1]
        sub = SUB_MAT[q_idx[r - 1], s_idx]
        cand = np.empty(N + 1, dtype=np.float64)
        cand[0] = prev[0] - GAP_PENALTY
        cand[1:] = np.maximum(prev[1:] - GAP_PENALTY, prev[:-1] + sub)
        dp[r] = np.maximum.accumulate(cand + ramp) - ramp

    scores = dp[L, 1:] / (2.0 * L)
    order = np.argsort(scores)[::-1]
    min_sep = max(3, L // 3)
    picked_j: list[int] = []
    candidates: list[Candidate] = []

    for pos in order:
        sc = float(scores[pos])
        if sc < min_sim:
            break
        j_local = int(pos) + 1
        if any(abs(j_local - pj) < min_sep for pj in picked_j):
            continue
        r, c = L, j_local
        while r > 0:
            val = float(dp[r, c])
            if c > 0 and abs(val - (float(dp[r - 1, c - 1]) + float(SUB_MAT[q_idx[r - 1], s_idx[c - 1]]))) < 1e-6:
                r -= 1
                c -= 1
            elif abs(val - (float(dp[r - 1, c]) - GAP_PENALTY)) < 1e-6:
                r -= 1
            elif c > 0:
                c -= 1
            else:
                r -= 1
        i_local = c
        if j_local <= i_local:
            continue
        span_len = j_local - i_local
        if span_len < max(2, int(L * 0.30)) or span_len > max(L + 12, int(L * 2.1)):
            continue

        gi = offset + i_local
        gj = offset + j_local
        orig_span = gj - gi
        while gj - gi > max(3, int(L * 0.45)):
            trimmed = False
            for split in range(gj - 1, max(gi + 2, gj - 5), -1):
                if float(stream.t_start[split]) - float(stream.t_end[split - 1]) > 2.2:
                    gj = split
                    trimmed = True
                    break
            if not trimmed:
                for split in range(gi + 1, min(gj - 2, gi + 5)):
                    if float(stream.t_start[split]) - float(stream.t_end[split - 1]) > 2.2:
                        gi = split
                        trimmed = True
                        break
            if not trimmed:
                break

        if (gj - gi) < orig_span:
            # Recompute true similarity after trimming across >2.2s gaps
            sc = _recompute_pair_sim(q_idx, stream.idx_arr[gi:gj])
            if sc < min_sim:
                continue

        if gj - gi > 1:
            gaps = stream.t_start[gi + 1 : gj] - stream.t_end[gi : gj - 1]
            if float(np.max(gaps)) > 4.5:
                continue

        t0 = float(stream.t_start[gi])
        t1 = float(stream.t_end[gj - 1])
        max_dur = max(20.0, L * 0.85)
        if t1 - t0 > max_dur or t1 <= t0:
            continue
        if env is not None and (t1 - t0) > 2.8:
            if env.max_silence_inside(t0, t1, db_thresh=env.silence_thresh) > max_internal_silence:
                continue

        picked_j.append(j_local)
        mean_p = float(np.mean(stream.prob[gi:gj]))
        candidates.append(Candidate(i=gi, j=gj, sim=sc, t0=t0, t1=t1, mean_prob=mean_p))
        if len(candidates) >= max_peaks:
            break

    candidates.sort(key=lambda x: x.i)
    return candidates


def match_threshold(phonetic_len: int, relax: float = 0.0) -> float:
    if phonetic_len <= 5:
        base = 0.50
    elif phonetic_len <= 10:
        base = 0.39
    elif phonetic_len <= 18:
        base = 0.33
    else:
        base = 0.28
    return max(0.22, base - relax)


def global_monotonic_dp(
    phonetics: list[str],
    all_cands: list[list[Candidate]],
    studio_times: list[tuple[float, float] | None] | None = None,
    use_lrc_tiebreak: bool = True,
    relax: float = 0.0,
) -> list[Candidate | None]:
    M = len(phonetics)
    if M == 0:
        return []

    # Precompute O(1) prefix sums of minimum skipped-line durations
    prefix_skip = [0.0] * (M + 1)
    for idx_m in range(M):
        prefix_skip[idx_m + 1] = prefix_skip[idx_m] + max(0.40, min(1.8, len(phonetics[idx_m]) * 0.050))

    dp_score: list[list[float]] = []
    dp_back: list[list[tuple[int, int] | None]] = []

    for k in range(M):
        L = len(phonetics[k])
        thresh = match_threshold(L, relax=relax)
        w = max(1.0, L ** 0.75)
        cands = all_cands[k]
        st_k = studio_times[k] if (use_lrc_tiebreak and studio_times is not None) else None
        scores_k: list[float] = []
        backs_k: list[tuple[int, int] | None] = []

        for c in cands:
            base = (c.sim - thresh) * w
            if base <= 0.0:
                scores_k.append(-1e9)
                backs_k.append(None)
                continue
            best_val = base
            best_prev: tuple[int, int] | None = None

            for p in range(k - 1, -1, -1):
                pcands = all_cands[p]
                if not pcands:
                    continue
                pscores = dp_score[p]
                line_jump = k - p
                min_skip_sec = (prefix_skip[k] - prefix_skip[p + 1]) if line_jump > 1 else 0.0
                st_p = studio_times[p] if (st_k is not None and studio_times is not None) else None
                exp_gap = (st_k[0] - st_p[1]) if (st_p is not None and st_k is not None) else None
                check_lrc_gap = (
                    exp_gap is not None
                    and line_jump <= 3
                    and -1.0 <= exp_gap <= 14.0
                )

                for pi, pc in enumerate(pcands):
                    ps = pscores[pi]
                    if ps < -1e8:
                        continue
                    overlap_chars = pc.j - c.i
                    if overlap_chars > 3:
                        continue
                    if c.i <= pc.i or c.j <= pc.j:
                        continue
                    act_gap = c.t0 - pc.t1
                    if act_gap < -0.55:
                        continue

                    bonus = -0.02 * w * max(0, overlap_chars)
                    if line_jump > 1:
                        if line_jump < 4:
                            if act_gap < min_skip_sec:
                                continue
                        elif act_gap < min_skip_sec:
                            # Soft penalty on large jumps (>=4 lines) so unannotated short-ver cuts still connect
                            deficit_ratio = (min_skip_sec - max(0.0, act_gap)) / max(1.0, min_skip_sec)
                            bonus -= 0.08 * w * deficit_ratio

                    if check_lrc_gap and exp_gap is not None:
                        err = abs(act_gap - exp_gap)
                        if err <= 2.5:
                            bonus += 0.08 * w
                        elif err <= 6.0:
                            bonus += 0.03 * w
                        elif line_jump == 1 and exp_gap <= 3.0 and act_gap > 45.0:
                            bonus -= 0.05 * w

                    val = ps + base + bonus
                    if val > best_val:
                        best_val = val
                        best_prev = (p, pi)

            scores_k.append(best_val)
            backs_k.append(best_prev)

        dp_score.append(scores_k)
        dp_back.append(backs_k)

    best_total = 0.0
    best_end: tuple[int, int] | None = None
    for k in range(M):
        for ci, sc in enumerate(dp_score[k]):
            if sc > best_total:
                best_total = sc
                best_end = (k, ci)

    matched: list[Candidate | None] = [None] * M
    cur = best_end
    while cur is not None:
        k, ci = cur
        matched[k] = all_cands[k][ci]
        cur = dp_back[k][ci]
    return matched


def align_lines_to_lrc(phonetics: list[str], lrc_stream: TimedStream | None) -> list[tuple[float, float] | None]:
    M = len(phonetics)
    if lrc_stream is None or M == 0:
        return [None] * M
    all_cands = [
        semi_global_candidates(ph, lrc_stream, env=None, min_sim=0.35, max_peaks=15)
        for ph in phonetics
    ]
    matched = global_monotonic_dp(phonetics, all_cands, studio_times=None, use_lrc_tiebreak=False)
    return [(m.t0, m.t1) if (m is not None and m.sim >= 0.45) else None for m in matched]


def bracketed_local_recovery(
    phonetics: list[str],
    matched: list[Candidate | None],
    methods: list[str],
    studio_times: list[tuple[float, float] | None],
    stream: TimedStream,
    env: VocalEnvelope,
) -> None:
    M = len(phonetics)
    k = 0
    while k < M:
        if matched[k] is not None:
            k += 1
            continue
        run_end = k
        while run_end < M and matched[run_end] is None:
            run_end += 1

        left_m = matched[k - 1] if k > 0 else None
        right_m = matched[run_end] if run_end < M else None
        left_j = left_m.j if left_m is not None else 0
        right_i = right_m.i if right_m is not None else len(stream.chars)
        left_t = left_m.t1 if left_m is not None else 0.0
        right_t = right_m.t0 if right_m is not None else 1e9

        if right_i - left_j >= 2:
            sub_phs = phonetics[k:run_end]
            sub_st = studio_times[k:run_end]
            sub_n = len(sub_phs)
            sub_durs = [max(0.40, min(1.8, len(ph) * 0.050)) for ph in sub_phs]
            sub_pref = [0.0] * (sub_n + 1)
            for si in range(sub_n):
                sub_pref[si + 1] = sub_pref[si] + sub_durs[si]
            total_sub = sub_pref[sub_n]

            sub_cands: list[list[Candidate]] = []
            for offset_idx, ph in enumerate(sub_phs):
                min_before = sub_pref[offset_idx]
                min_after = total_sub - sub_pref[offset_idx + 1]
                raw_cands = semi_global_candidates(
                    ph, stream, env=env, min_sim=0.22, max_peaks=12, sub_range=(left_j, right_i),
                )
                filtered = [
                    c for c in raw_cands
                    if (left_m is None or (c.t0 - left_t) >= min_before - 0.15)
                    and (right_m is None or (right_t - c.t1) >= min_after - 0.15)
                ]
                sub_cands.append(filtered)

            sub_matched = global_monotonic_dp(
                sub_phs, sub_cands, studio_times=sub_st, use_lrc_tiebreak=True, relax=0.06
            )
            for offset_idx, m in enumerate(sub_matched):
                if m is not None:
                    matched[k + offset_idx] = m
                    methods[k + offset_idx] = "asr_bracketed_dp"
        k = run_end


# ---------------------------------------------------------------------------
# Gap Filling & Strict 20ms RMS Refinement (bleed-masked + adaptive silence)
# ---------------------------------------------------------------------------
def fill_unmatched_gaps(
    phonetics: list[str],
    anchored: list[tuple[float, float, float, str] | None],
    studio_times: list[tuple[float, float] | None],
    env: VocalEnvelope,
    song_max_t: float,
) -> list[tuple[float, float, float, str]]:
    M = len(phonetics)
    if M == 0:
        return []
    res = list(anchored)

    def estimate_line_dur(idx: int) -> float:
        st = studio_times[idx]
        if st is not None and 0.5 <= (st[1] - st[0]) <= 15.0:
            return st[1] - st[0]
        return max(1.0, min(8.0, len(phonetics[idx]) * 0.16))

    k = 0
    while k < M:
        if res[k] is not None:
            k += 1
            continue
        run_end = k
        while run_end < M and res[run_end] is None:
            run_end += 1
        count = run_end - k

        prev_idx = k - 1 if k > 0 else None
        next_idx = run_end if run_end < M else None
        t_left = res[prev_idx][1] if prev_idx is not None else 0.0
        t_right = res[next_idx][0] if next_idx is not None else min(song_max_t, env.duration)
        live_span = max(0.0, t_right - t_left)

        islands = env.vocal_islands(
            t_min=t_left + 0.05,
            t_max=max(t_left + 0.1, t_right - 0.05),
            min_dur=0.35,
            bridge_sec=0.35,
        )

        st_prev = studio_times[prev_idx] if prev_idx is not None else None
        st_next = studio_times[next_idx] if next_idx is not None else None
        st_run = [studio_times[i] for i in range(k, run_end)]
        has_full_lrc = all(x is not None for x in st_run)
        studio_span = (st_next[0] - st_prev[1]) if (st_prev is not None and st_next is not None) else None

        max_sil = env.max_silence_inside(t_left, t_right, db_thresh=env.silence_thresh) if live_span > 1.0 else 0.0
        # NEVER extrapolate linearly across >= 4.0s silence!
        is_continuous = (
            prev_idx is not None
            and next_idx is not None
            and live_span > 0.2
            and max_sil < 4.0
            and (
                studio_span is None
                or (studio_span > 0.3 and 0.45 <= live_span / studio_span <= 1.85)
                or live_span <= 12.0
            )
        )

        if is_continuous:
            if has_full_lrc and st_prev is not None and st_next is not None and (st_next[0] - st_prev[1]) > 0.3:
                s_base = st_prev[1]
                s_tot = st_next[0] - s_base
                for idx in range(k, run_end):
                    st0, st1 = studio_times[idx]  # type: ignore[misc]
                    r0 = max(0.0, min(0.98, (st0 - s_base) / s_tot))
                    r1 = min(1.0, max(r0 + 0.02, (st1 - s_base) / s_tot))
                    res[idx] = (t_left + r0 * live_span, t_left + r1 * live_span, 0.30, "interpolated_lrc")
            else:
                weights = [max(3, len(phonetics[i])) for i in range(k, run_end)]
                w_tot = sum(weights)
                acc = 0.0
                for offset_i, idx in enumerate(range(k, run_end)):
                    a = t_left + (acc / w_tot) * live_span
                    acc += weights[offset_i]
                    b = t_left + (acc / w_tot) * live_span
                    res[idx] = (a, b, 0.25, "interpolated_uniform")
        else:
            cur_min_t = t_left
            used_islands: set[int] = set()
            for pos_i, idx in enumerate(range(k, run_end)):
                rem = count - pos_i
                est_d = estimate_line_dur(idx)
                avail = max(0.0, t_right - cur_min_t)
                min_slot = min(0.4, avail / max(1, rem))

                pred_start = None
                st = studio_times[idx]
                if st is not None:
                    d_prev = (st[0] - st_prev[1]) if st_prev is not None else 1e9
                    d_next = (st_next[0] - st[1]) if st_next is not None else 1e9
                    if d_prev <= d_next and st_prev is not None and abs(d_prev) < 25.0:
                        pred_start = t_left + max(0.0, d_prev)
                    elif st_next is not None and abs(d_next) < 25.0:
                        pred_start = t_right - max(0.0, d_next) - est_d
                    elif prev_idx is None and st_next is not None:
                        pred_start = t_right - (st_next[0] - st[0])
                    elif next_idx is None and st_prev is not None:
                        pred_start = t_left + (st[0] - st_prev[1])

                best_isl = None
                best_dist = 1e9
                for ii, (ia, ib) in enumerate(islands):
                    if ii in used_islands or ib <= cur_min_t + 0.15:
                        continue
                    ia_c = max(cur_min_t, ia)
                    if pred_start is not None:
                        dist = abs(ia_c - pred_start)
                        if dist <= 8.0 and dist < best_dist:
                            best_dist = dist
                            best_isl = (ii, ia_c, ib)
                    elif len(islands) == count:
                        best_isl = (ii, ia_c, ib)
                        break

                max_end_here = max(cur_min_t + min_slot, t_right - (rem - 1) * min_slot)
                if best_isl is not None:
                    ii, ia, ib = best_isl
                    used_islands.add(ii)
                    a = min(ia, max_end_here - min_slot)
                    b = min(ib, max_end_here, a + max(est_d * 1.35, 2.5)) if count > 1 else min(ib, max_end_here)
                    b = max(a + min_slot, b)
                    res[idx] = (a, b, 0.35, "vocal_island_lrc")
                    cur_min_t = b
                elif pred_start is not None:
                    a = max(cur_min_t, min(max_end_here - min_slot, pred_start))
                    b = max(a + min_slot, min(max_end_here, a + est_d))
                    res[idx] = (a, b, 0.20, "interpolated_lrc")
                    cur_min_t = b
                else:
                    step = min(est_d, avail / max(1, rem))
                    if next_idx is not None and prev_idx is None:
                        a = max(cur_min_t, t_right - rem * step)
                    else:
                        a = cur_min_t
                    b = max(a + min_slot, min(max_end_here, a + step))
                    res[idx] = (a, b, 0.15, "interpolated_uniform")
                    cur_min_t = b

        k = run_end

    return [x for x in res if x is not None]


def _enforce_monotonic_bounds(
    refined: list[list[Any]],
    max_t: float,
    *,
    min_d: float = 0.20,
    readability_floor: float = 0.45,
    apply_readability_floor: bool = True,
    short_shout_flags: list[bool] | None = None,
    long_sung_flags: list[bool] | None = None,
    priority_indices: set[int] | None = None,
) -> None:
    """In-place strict monotonic hygiene, rounding, and integer-ms tail back-shift validation.

    Guarantees after return:
      - ``0.0 <= refined[k][0] < refined[k][1] <= math.floor(max_t * 1000) / 1000.0``
      - ``refined[k][0] >= refined[k - 1][1]`` for all ``k >= 1``
    """
    M = len(refined)
    if M == 0:
        return
    max_ms = max(M, int(math.floor(max(0.05, max_t) * 1000.0)))
    max_t_r = max_ms / 1000.0
    eff_min_d = min(min_d, max_t_r / max(1, M))
    prio = priority_indices or set()

    for k in range(M):
        refined[k][0] = max(0.0, min(float(refined[k][0]), max_t_r - eff_min_d))
        refined[k][1] = max(refined[k][0] + eff_min_d, min(float(refined[k][1]), max_t_r))

    for k in range(1, M):
        if refined[k][0] < refined[k - 1][1]:
            ps, pe = refined[k - 1][0], refined[k - 1][1]
            cs, ce = refined[k][0], refined[k][1]
            if k in prio and (k - 1) not in prio and cs >= ps + eff_min_d:
                refined[k - 1][1] = cs
            elif (k - 1) in prio and k not in prio:
                refined[k][0] = pe
                refined[k][1] = max(pe + eff_min_d, ce)
            else:
                if (
                    short_shout_flags is not None
                    and long_sung_flags is not None
                    and short_shout_flags[k]
                    and long_sung_flags[k - 1]
                ):
                    # Short shout guard: never slice off >0.15s of preceding sung lyric tail
                    target_split = max(cs, pe - 0.15)
                else:
                    target_split = 0.5 * (pe + cs)
                lo = ps + eff_min_d
                hi = ce - eff_min_d
                if lo <= hi:
                    split = max(lo, min(hi, target_split))
                    refined[k - 1][1] = split
                    refined[k][0] = split
                else:
                    refined[k][0] = pe
                    refined[k][1] = max(pe + eff_min_d, ce)

    if refined[-1][1] > max_t_r:
        j = M - 1
        while j > 0 and refined[j][0] + (M - j) * eff_min_d > max_t_r:
            j -= 1
        t0 = min(refined[j][0], max(0.0, max_t_r - (M - j) * eff_min_d))
        step = (max_t_r - t0) / (M - j)
        for idx in range(j, M):
            refined[idx][0] = t0 + (idx - j) * step
            refined[idx][1] = t0 + (idx - j + 1) * step

    if apply_readability_floor:
        for k in range(M):
            if refined[k][1] - refined[k][0] < readability_floor:
                nxt = refined[k + 1][0] if k + 1 < M else max_t_r
                refined[k][1] = min(nxt, refined[k][0] + readability_floor)

    # Integer-millisecond rounding & repair (handles k == 0 and tail overflow cleanly)
    min_slot_ms = max(1, min(100, max_ms // max(1, M)))
    spans_ms: list[list[int]] = []
    for k in range(M):
        s_ms = max(0, min(max_ms, int(round(refined[k][0] * 1000.0))))
        e_ms = max(0, min(max_ms, int(round(refined[k][1] * 1000.0))))
        spans_ms.append([s_ms, e_ms])

    # Repair k == 0 first
    if spans_ms[0][1] <= spans_ms[0][0]:
        if spans_ms[0][0] >= max_ms:
            spans_ms[0][0] = max(0, max_ms - min_slot_ms)
        spans_ms[0][1] = min(max_ms, spans_ms[0][0] + min_slot_ms)

    # Forward monotonic pass
    for k in range(1, M):
        if spans_ms[k][0] < spans_ms[k - 1][1]:
            spans_ms[k][0] = spans_ms[k - 1][1]
        if spans_ms[k][1] <= spans_ms[k][0]:
            spans_ms[k][1] = min(max_ms, spans_ms[k][0] + min_slot_ms)

    # Back-shift tail block [j..M) cleanly if any cue collapsed against max_ms
    needs_backshift = any(s >= e or e > max_ms for s, e in spans_ms) or any(
        spans_ms[k][0] < spans_ms[k - 1][1] for k in range(1, M)
    )
    if needs_backshift:
        j = M - 1
        while j > 0 and (
            spans_ms[j][0] + (M - j) * min_slot_ms > max_ms
            or spans_ms[j][1] <= spans_ms[j][0]
            or spans_ms[j][0] < spans_ms[j - 1][1]
        ):
            j -= 1
        while j > 0 and spans_ms[j - 1][1] + (M - j) * min_slot_ms > max_ms:
            j -= 1
        t0_ms = min(spans_ms[j][0], max(0, max_ms - (M - j) * min_slot_ms))
        if j > 0:
            t0_ms = max(t0_ms, spans_ms[j - 1][1])
        count = M - j
        avail_ms = max(count, max_ms - t0_ms)
        for off_i in range(count):
            idx = j + off_i
            s_i = t0_ms + (avail_ms * off_i) // count
            e_i = t0_ms + (avail_ms * (off_i + 1)) // count
            if e_i <= s_i:
                e_i = s_i + 1
            spans_ms[idx] = [s_i, e_i]

    for k in range(M):
        refined[k][0] = spans_ms[k][0] / 1000.0
        refined[k][1] = spans_ms[k][1] / 1000.0

    for k in range(M):
        assert refined[k][1] > refined[k][0], f"Zero/negative duration at idx {k}: {refined[k]}"
        if k > 0:
            assert refined[k][0] >= refined[k - 1][1], f"Overlap at idx {k}: {refined[k - 1]} vs {refined[k]}"


def refine_boundaries_with_rms(
    spans: list[tuple[float, float, float, str]],
    env: VocalEnvelope,
    song_max_t: float,
    phonetics: list[str] | None = None,
) -> list[tuple[float, float, float, str]]:
    """Snap line starts/ends to 20ms isolated vocal RMS with bleed-mask, adaptive silence & short-shout guards."""
    M = len(spans)
    if M == 0:
        return []
    refined = [[float(s), float(e), float(c), str(m)] for s, e, c, m in spans]
    orig_durs = [float(e) - float(s) for s, e, _, _ in spans]
    max_t = min(song_max_t, env.duration)
    sil_thr = env.silence_thresh

    short_flags = [
        (phonetics is not None and idx < len(phonetics) and len(phonetics[idx]) <= 8) or (orig_durs[idx] < 1.2)
        for idx in range(M)
    ]
    long_flags = [
        (len(phonetics[idx]) >= 12) if (phonetics is not None and idx < len(phonetics)) else (orig_durs[idx] >= 2.0)
        for idx in range(M)
    ]

    for k in range(M):
        s, e, conf, method = refined[k]
        prev_e = refined[k - 1][1] if k > 0 else 0.0
        next_s = refined[k + 1][0] if k + 1 < M else max_t

        s = max(0.0, min(s, max(0.0, max_t - 0.15)))
        e = max(s + 0.15, min(e, max_t))
        protect_prev_tail = (k > 0 and short_flags[k] and long_flags[k - 1])

        # 1. Start refinement (bleed-masked + adaptive silence_thresh)
        fs = env.frame_at(s)
        fe = env.frame_at(e)
        if fe > fs:
            act_sil = np.flatnonzero(env.active_slice(fs, fe + 1, sil_thr))
            if len(act_sil) > 0:
                lead_sil = int(act_sil[0]) * env.hop_sec
                if lead_sil > 0.30:
                    onset_t = float(env.times[fs + int(act_sil[0])])
                    s = max(prev_e, min(e - 0.25, onset_t - 0.06))
                    s = min(s, e - 0.15)
            fs = env.frame_at(s)
            if not env.is_frame_active(fs, env.active_thresh):
                lim_f = env.frame_at(min(e - 0.25, s + 3.0))
                if lim_f > fs:
                    ons = np.flatnonzero(env.active_slice(fs, lim_f + 1, env.onset_thresh))
                    if len(ons) > 0:
                        onset_t = float(env.times[fs + int(ons[0])])
                        s = max(prev_e, min(e - 0.25, onset_t - 0.06))
                        s = min(s, e - 0.15)
            elif not protect_prev_tail:
                back_f = env.frame_at(max(prev_e, s - 0.28))
                if back_f < fs:
                    sil = np.flatnonzero(~env.active_slice(back_f, fs, env.active_thresh))
                    if len(sil) > 0:
                        onset_f = back_f + int(sil[-1]) + 1
                        onset_t = float(env.times[min(onset_f, len(env.times) - 1)])
                        s = max(prev_e, min(s, onset_t - 0.06))
                        s = min(s, e - 0.15)

        # 2. End refinement (bleed-masked + adaptive silence_thresh)
        fs = env.frame_at(s)
        fe = env.frame_at(e)
        if fe > fs:
            act = np.flatnonzero(env.active_slice(fs, fe + 1, max(env.active_thresh, sil_thr)))
            if len(act) == 0:
                act = np.flatnonzero(env.active_slice(fs, fe + 1, sil_thr))
            if len(act) > 0:
                last_act_f = fs + int(act[-1])
                trailing_sil = (fe - last_act_f) * env.hop_sec
                if trailing_sil > 0.40:
                    e = max(s + 0.45, float(env.times[last_act_f]) + 0.15)
            fe2 = env.frame_at(e)
            if env.is_frame_active(fe2, env.active_thresh) and (next_s - e) > 0.20:
                hold_cap = 5.5 if k == M - 1 else 2.6
                max_ext = min(next_s - 0.04, e + hold_cap, max_t)
                lim_ext_f = env.frame_at(max_ext)
                if lim_ext_f > fe2:
                    # Bleed frames count as inactive (below = True), preventing guitar solos from extending lyrics
                    below = ~env.active_slice(fe2, lim_ext_f + 1, env.active_thresh)
                    consec = 0
                    drop_f = None
                    for idx_b, is_b in enumerate(below):
                        if is_b:
                            consec += 1
                            if consec >= 12:
                                drop_f = fe2 + idx_b - consec + 1
                                break
                        else:
                            consec = 0
                    if drop_f is not None:
                        e = min(max_ext, float(env.times[drop_f]) + 0.12)
                    else:
                        e = min(max_ext, e + (3.8 if k == M - 1 else 1.4))

        refined[k][0] = s
        refined[k][1] = max(s + 0.20, e)

    # 3. Strict monotonic hygiene & readability floor (>=0.45s where room permits)
    _enforce_monotonic_bounds(
        refined,
        max_t,
        min_d=0.20,
        readability_floor=0.45,
        apply_readability_floor=True,
        short_shout_flags=short_flags,
        long_sung_flags=long_flags,
    )
    return [(s, e, c, m) for s, e, c, m in refined]


# ---------------------------------------------------------------------------
# Strict Built-in Deep Self-Audit (mirrors Verifier Checklist §5.2!)
# ---------------------------------------------------------------------------
def self_audit_chapter(
    ch_id: str,
    out_lines: list[dict[str, Any]],
    studio_times: list[tuple[float, float] | None],
    align_indices: list[int],
    phonetics: list[str],
    env: VocalEnvelope,
    ch_start_abs: float,
    ch_dur: float,
    song_max_t: float,
    has_lrc: bool,
    extra_live_lines: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    silent_hallucinations = []
    lead_over_2s = []
    trail_over_2s = []
    internal_over_2s = []
    short_under_450ms = []
    over_compressed = []
    abnormally_stretched = []
    long_over_12s = []
    overlaps = []
    oob = []
    forbidden_zone = []

    ph_by_idx = {out_lines[line_i]["idx"]: phonetics[pos] for pos, line_i in enumerate(align_indices)}
    sil_thr = env.silence_thresh
    sil_floor = min(-45.0, sil_thr - 4.0)

    # Tuple: (idx, part, rs, re_, abs_s, abs_e, ja, method)
    rendered_segments: list[tuple[int, str, float, float, float, float, str, str]] = []
    for ln in out_lines:
        if ln.get("live_omitted") or ln.get("type") == "sfx" or ln.get("rel_start") is None:
            continue
        rs = float(ln["rel_start"])
        re_ = float(ln["rel_end"])
        abs_s = float(ln["abs_start"]) if ln.get("abs_start") is not None else (ch_start_abs + rs)
        abs_e = float(ln["abs_end"]) if ln.get("abs_end") is not None else (ch_start_abs + re_)
        rendered_segments.append((ln["idx"], "main", rs, re_, abs_s, abs_e, ln["ja"], ln["method"]))
        sp = ln.get("live_split_second_part")
        if isinstance(sp, dict) and "second_rel_start" in sp and "second_rel_end" in sp:
            s2_rs = float(sp["second_rel_start"])
            s2_re = float(sp["second_rel_end"])
            s2_as = float(sp.get("second_abs_start", ch_start_abs + s2_rs))
            s2_ae = float(sp.get("second_abs_end", ch_start_abs + s2_re))
            rendered_segments.append(
                (ln["idx"], "split_p2", s2_rs, s2_re, s2_as, s2_ae, str(sp.get("second_part_ja", "")), ln["method"])
            )

    for ex in extra_live_lines or []:
        if ex.get("rel_start") is None or ex.get("rel_end") is None:
            continue
        rs = float(ex["rel_start"])
        re_ = float(ex["rel_end"])
        abs_s = float(ex.get("abs_start", ch_start_abs + rs))
        abs_e = float(ex.get("abs_end", ch_start_abs + re_))
        rendered_segments.append(
            (int(ex.get("extra_idx", -1)), "extra", rs, re_, abs_s, abs_e, str(ex.get("ja", "")), str(ex.get("method", "live_adlib_verified")))
        )

    rendered_segments.sort(key=lambda x: (x[2], x[3]))
    for i, (idx, part, rs, re_, abs_s, abs_e, ja, method) in enumerate(rendered_segments):
        dur = round(re_ - rs, 3)
        if (
            rs < -0.001
            or re_ > ch_dur + 0.005
            or abs_s < -0.001
            or abs_e > MASTER_MAX_CS + 0.005
            or re_ <= rs
            or abs_e <= abs_s
        ):
            oob.append(
                {
                    "idx": idx,
                    "part": part,
                    "rel_start": rs,
                    "rel_end": re_,
                    "abs_start": round(abs_s, 3),
                    "abs_end": round(abs_e, 3),
                }
            )
        if re_ > song_max_t + 0.50:
            forbidden_zone.append(
                {"idx": idx, "part": part, "rel_end": re_, "song_max_t": round(song_max_t, 2), "ja": ja}
            )
        if i > 0 and rs < rendered_segments[i - 1][3] - 0.001:
            overlaps.append(
                {
                    "prev_idx": rendered_segments[i - 1][0],
                    "prev_part": rendered_segments[i - 1][1],
                    "idx": idx,
                    "part": part,
                    "prev_end": rendered_segments[i - 1][3],
                    "start": rs,
                }
            )
        if dur < 0.45:
            short_under_450ms.append({"idx": idx, "part": part, "dur": dur, "ja": ja})

        ph_len = len(ph_by_idx.get(idx, "")) if part == "main" else len(to_phonetic(ja))
        if dur < 0.80 and ph_len >= 12:
            over_compressed.append(
                {
                    "idx": idx,
                    "part": part,
                    "rel_start": rs,
                    "rel_end": re_,
                    "dur": dur,
                    "ph_len": ph_len,
                    "method": method,
                    "ja": ja,
                }
            )

        metrics = span_silence_metrics(
            env.rms_db,
            env.times,
            rs,
            re_,
            db_thresh=sil_thr,
            bleed_mask=env.bleed_mask,
            hop_sec=env.hop_sec,
        )
        p90 = round(metrics["p90_db"], 1)
        sil45 = round(env.silent_ratio(rs, re_, sil_floor), 3)
        lead_s = metrics["lead_silent"]
        trail_s = metrics["trail_silent"]
        igap_s = metrics["max_internal_gap"]

        if sil45 > 0.60 or p90 < sil_thr:
            silent_hallucinations.append(
                {
                    "idx": idx,
                    "part": part,
                    "rel_start": rs,
                    "rel_end": re_,
                    "dur": dur,
                    "p90_db": p90,
                    "sil45": sil45,
                    "ja": ja,
                }
            )
        if lead_s > 2.0:
            lead_over_2s.append({"idx": idx, "part": part, "rel_start": rs, "rel_end": re_, "lead40": round(lead_s, 2), "ja": ja})
        if trail_s > 2.0:
            trail_over_2s.append({"idx": idx, "part": part, "rel_start": rs, "rel_end": re_, "trail40": round(trail_s, 2), "ja": ja})
        if igap_s > 2.0:
            internal_over_2s.append({"idx": idx, "part": part, "rel_start": rs, "rel_end": re_, "igap40": round(igap_s, 2), "ja": ja})
        if dur > 12.0:
            long_over_12s.append({"idx": idx, "part": part, "rel_start": rs, "rel_end": re_, "dur": dur, "sil45": sil45, "p90_db": p90, "ja": ja})
        if (dur > 12.0 and sil45 > 0.15) or (dur > 6.5 and ph_len > 0 and (dur / ph_len) > 0.60 and sil45 > 0.25):
            abnormally_stretched.append({"idx": idx, "part": part, "rel_start": rs, "rel_end": re_, "dur": dur, "ph_len": ph_len, "sil45": sil45, "ja": ja})

    # Local LRC delta jump audit (>2.0s jump vs surrounding window median)
    lrc_delta_jumps = []
    pos_to_line = {pos: out_lines[line_i] for pos, line_i in enumerate(align_indices)}
    deltas: list[tuple[int, int, float]] = []
    for pos, st in enumerate(studio_times):
        ln = pos_to_line[pos]
        if st is None or ln.get("live_omitted") or ln.get("rel_start") is None:
            continue
        deltas.append((pos, ln["idx"], float(ln["rel_start"]) - st[0]))

    for di, (pos, idx, dval) in enumerate(deltas):
        neigh = [deltas[j][2] for j in range(max(0, di - 3), min(len(deltas), di + 4)) if j != di]
        if len(neigh) >= 2:
            loc_med = float(np.median(neigh))
            jump = dval - loc_med
            if abs(jump) > 2.0:
                ln = pos_to_line[pos]
                lrc_delta_jumps.append(
                    {
                        "idx": idx,
                        "rel_start": ln["rel_start"],
                        "rel_end": ln["rel_end"],
                        "lrc_start": round(studio_times[pos][0], 2),  # type: ignore[index]
                        "delta": round(dval, 2),
                        "local_med_delta": round(loc_med, 2),
                        "jump_sec": round(jump, 2),
                        "method": ln["method"],
                        "ja": ln["ja"],
                    }
                )

    # Consecutive interpolated regions audit
    interp_methods = {"interpolated_lrc", "interpolated_uniform"}
    consecutive_interpolated_runs = []
    cur_run: list[dict[str, Any]] = []

    def _flush_run() -> None:
        if len(cur_run) >= 2:
            consecutive_interpolated_runs.append(
                {
                    "start_idx": cur_run[0]["idx"],
                    "end_idx": cur_run[-1]["idx"],
                    "count": len(cur_run),
                    "rel_start": cur_run[0]["rel_start"],
                    "rel_end": cur_run[-1]["rel_end"],
                    "has_lrc": has_lrc,
                    "sample_ja": [x["ja"] for x in cur_run[:3]],
                }
            )

    for ln in out_lines:
        if ln.get("live_omitted") or ln.get("type") == "sfx" or ln.get("rel_start") is None:
            _flush_run()
            cur_run = []
            continue
        if ln.get("method") in interp_methods:
            cur_run.append(ln)
        else:
            _flush_run()
            cur_run = []
    _flush_run()

    # Check leading/trailing unaligned vocal islands
    leading_vocal_islands = []
    trailing_vocal_islands = []
    if rendered_segments:
        first_s = rendered_segments[0][2]
        last_e = rendered_segments[-1][3]
        if first_s > 2.0:
            leading_vocal_islands = [
                [round(a, 2), round(b, 2)]
                for a, b in env.vocal_islands(0.0, first_s - 0.5, min_dur=1.5, bridge_sec=0.8)
            ]
        eff_end = min(song_max_t, env.duration)
        if eff_end - last_e > 2.0:
            trailing_vocal_islands = [
                [round(a, 2), round(b, 2)]
                for a, b in env.vocal_islands(last_e + 0.5, eff_end, min_dur=1.5, bridge_sec=0.8)
            ]

    strict_pass = (
        len(silent_hallucinations) == 0
        and len(lead_over_2s) == 0
        and len(trail_over_2s) == 0
        and len(internal_over_2s) == 0
        and len(overlaps) == 0
        and len(oob) == 0
        and len(forbidden_zone) == 0
    )

    return {
        "strict_rms_pass": strict_pass,
        "silence_thresh_db": round(sil_thr, 1),
        "bleed_mask_active": env.bleed_mask is not None,
        "silent_hallucinations": silent_hallucinations,
        "lead_over_2s": lead_over_2s,
        "trail_over_2s": trail_over_2s,
        "internal_over_2s": internal_over_2s,
        "overlaps": overlaps,
        "oob": oob,
        "forbidden_zone": forbidden_zone,
        "short_under_450ms": short_under_450ms,
        "over_compressed": over_compressed,
        "abnormally_stretched": abnormally_stretched,
        "long_over_12s": long_over_12s,
        "lrc_delta_jumps": lrc_delta_jumps,
        "consecutive_interpolated_runs": consecutive_interpolated_runs,
        "leading_vocal_islands": leading_vocal_islands,
        "trailing_vocal_islands": trailing_vocal_islands,
    }


# ---------------------------------------------------------------------------
# Per-Chapter Alignment Pipeline
# ---------------------------------------------------------------------------
def align_song_chapter(
    ch_meta: dict[str, Any],
    overrides_all: dict[str, Any],
    fast_lrc_entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    raw_cid = str(ch_meta.get("chapter_id") or ch_meta["id"]).strip()
    ch_id = normalize_chapter_id(raw_cid) or raw_cid
    ch_num = chapter_num_from_id(ch_id) or 0
    slug = str(ch_meta.get("slug") or "")
    ch_start_abs = meta_abs_start(ch_meta)
    ch_dur = meta_duration(ch_meta)
    ch_end_abs = float(ch_meta["end_sec"]) if ch_meta.get("end_sec") is not None else (ch_start_abs + ch_dur)
    tail_trim = ch_meta.get("tail_trim_sec")

    bi_path = resolve_bilingual_path(ch_id, slug=slug)
    if bi_path is None:
        raise FileNotFoundError(f"Bilingual JSON not found for {ch_id} (slug={slug!r})")
    bilingual = read_json(bi_path)
    if not slug:
        slug = str(bilingual.get("slug") or "")

    asr_path = resolve_asr_path(ch_id, "_asr.json")
    has_asr = asr_path is not None and asr_path.exists()
    asr_data = read_json(asr_path) if has_asr and asr_path is not None else {"segments": []}

    wav_path = VOCALS_DIR / f"{ch_id}_vocals.wav"
    if not wav_path.exists() and raw_cid != ch_id:
        alt_wav = VOCALS_DIR / f"{raw_cid}_vocals.wav"
        if alt_wav.exists():
            wav_path = alt_wav

    raw_wav_path = RAW_DIR / f"{ch_id}.wav"
    if not raw_wav_path.exists() and raw_cid != ch_id:
        alt_raw = RAW_DIR / f"{raw_cid}.wav"
        if alt_raw.exists():
            raw_wav_path = alt_raw

    # Load raw chapter WAV ONCE per chapter (shared between bleed_mask and SFX transient detector)
    raw_audio_cache: tuple[np.ndarray, int] | None = None
    if raw_wav_path.exists() and raw_wav_path.stat().st_size > 1024:
        raw_audio_cache = load_mono_16k(raw_wav_path)

    env = build_vocal_envelope(wav_path, raw_audio=raw_audio_cache)
    if ch_dur <= 0.0:
        ch_dur = env.duration
        ch_end_abs = ch_start_abs + ch_dur

    max_abs_rel = max(0.5, MASTER_MAX_CS - ch_start_abs)
    song_max_t = min(ch_dur, env.duration, max_abs_rel)
    if tail_trim is not None and float(tail_trim) > 0:
        song_max_t = min(song_max_t, float(tail_trim))

    # Resolve live_overrides BEFORE Stage 2A so omitted lines do NOT distort DP or RMS!
    ch_ov = overrides_all.get(ch_id) or overrides_all.get(raw_cid) or {}
    omitted_idxs: set[int] = set(int(x) for x in (ch_ov.get("live_omitted") or []))
    live_deviations: list[dict[str, Any]] = list(ch_ov.get("live_deviations") or [])
    extra_live_lines: list[dict[str, Any]] = list(ch_ov.get("live_extra_lines") or [])

    lines = bilingual["lines"]
    # P1 fix: exclude BOTH sfx and live_omitted lines BEFORE Stage 2A DP!
    align_indices = [
        i
        for i, ln in enumerate(lines)
        if ln.get("type") != "sfx" and int(ln["idx"]) not in omitted_idxs
    ]
    sung_texts = [str(lines[i].get("sung_ja") or lines[i]["ja"]) for i in align_indices]
    phonetics = [to_phonetic(t) for t in sung_texts]

    lrc_path = resolve_lrc_path(BASE_DIR, ch_id, ch_meta=ch_meta, slug=slug, lrc_dir=EXPLICIT_LRC_DIR)
    _, lrc_stream = parse_lrc(lrc_path)

    # Optional dual-raw ASR supplement (for ultra-quiet whisper/spoken parts)
    extra_segs = []
    raw_asr_path = resolve_asr_path(ch_id, "_raw_asr.json")
    if raw_asr_path is not None and raw_asr_path.exists():
        raw_asr = read_json(raw_asr_path)
        voc_segs = [
            s
            for s in (asr_data.get("segments") or [])
            if not is_hallucination(
                s.get("text", ""),
                avg_logprob=float(s.get("avg_logprob", 0.0)),
                no_speech_prob=float(s["no_speech_prob"]) if s.get("no_speech_prob") is not None else None,
                allowed_phrases=sung_texts,
                target_phonetics=phonetics,
            )
        ]
        for rs in raw_asr.get("segments") or []:
            rtxt = (rs.get("text") or "").strip()
            if is_hallucination(
                rtxt,
                avg_logprob=float(rs.get("avg_logprob", 0.0)),
                no_speech_prob=float(rs["no_speech_prob"]) if rs.get("no_speech_prob") is not None else None,
                allowed_phrases=sung_texts,
                target_phonetics=phonetics,
            ):
                continue
            rs0, rs1 = float(rs["start"]), float(rs["end"])
            if rs0 >= song_max_t or rs1 <= rs0:
                continue
            # P1 fix: exact overlap filter (works even for short <1.0s vocal segments)
            overlaps_voc = False
            for vs in voc_segs:
                vs_start, vs_end = float(vs["start"]), float(vs["end"])
                overlap = min(rs1, vs_end) - max(rs0, vs_start)
                if overlap > min(0.3, 0.5 * max(0.0, vs_end - vs_start)):
                    overlaps_voc = True
                    break
            if not overlaps_voc:
                sc = dict(rs)
                sc["allow_low_rms"] = True
                sc["from_raw"] = True
                extra_segs.append(sc)

    stream = build_asr_stream(
        asr_data,
        env,
        song_max_t=song_max_t,
        extra_segments=extra_segs,
        target_phonetics=phonetics,
        allowed_phrases=sung_texts,
    )

    studio_times = align_lines_to_lrc(phonetics, lrc_stream)

    # Stage 2A: Whisper Phonetic DP + Bracketed Local Recovery (or verified fast-LRC click-track shift)
    if len(align_indices) == 0:
        matched: list[Candidate | None] = []
        final_spans: list[tuple[float, float, float, str]] = []
    else:
        if has_asr:
            all_cands = [
                semi_global_candidates(ph, stream, env=env, min_sim=0.24, max_peaks=30)
                for ph in phonetics
            ]
            matched = global_monotonic_dp(phonetics, all_cands, studio_times=studio_times, use_lrc_tiebreak=True)
            methods = ["asr_phonetic_dp" if m is not None else "unmatched" for m in matched]
            bracketed_local_recovery(phonetics, matched, methods, studio_times, stream, env)

            anchored: list[tuple[float, float, float, str] | None] = [
                (m.t0, m.t1, round(min(1.0, m.sim), 3), methods[k]) if m is not None else None
                for k, m in enumerate(matched)
            ]
        elif fast_lrc_entry is not None and lrc_stream is not None:
            med_off = float(fast_lrc_entry["median_offset_sec"])
            matched = [None] * len(phonetics)
            anchored = []
            for st in studio_times:
                if st is None:
                    anchored.append(None)
                else:
                    s0 = max(0.0, min(max(0.0, song_max_t - 0.25), st[0] + med_off))
                    s1 = min(song_max_t, max(s0 + 0.25, st[1] + med_off))
                    anchored.append((round(s0, 3), round(s1, 3), 0.90, "fast_lrc_rms_refined"))
        else:
            raise FileNotFoundError(
                f"Neither ASR JSON nor eligible fast_lrc_report entry available for {ch_id}"
            )

        # Stage 2B: Smart Gap Filling (NO cross-silence LRC extrapolation!) + 20ms RMS Refinement
        raw_spans = fill_unmatched_gaps(phonetics, anchored, studio_times, env, song_max_t)
        final_spans = refine_boundaries_with_rms(raw_spans, env, song_max_t, phonetics=phonetics)

    # Stage 2C: Data-Driven Verified Live Arrangement Overrides (span_overrides & live_splits)
    split_meta: dict[int, dict[str, Any]] = {}
    if ch_ov and final_spans:
        mut = [list(x) for x in final_spans]
        idx_to_pos = {int(lines[line_i]["idx"]): pos for pos, line_i in enumerate(align_indices)}
        manual_positions: set[int] = set()
        max_t_eff = min(song_max_t, env.duration)
        max_t_r = math.floor(max(0.05, max_t_eff) * 1000.0) / 1000.0

        for k_str, ov_span in (ch_ov.get("span_overrides") or {}).items():
            idx_int = int(k_str)
            if idx_int in idx_to_pos:
                pos = idx_to_pos[idx_int]
                rs_ov = round(min(max(0.0, max_t_r - 0.10), max(0.0, float(ov_span["rel_start"]))), 3)
                re_ov = round(min(max_t_r, max(rs_ov + 0.10, float(ov_span["rel_end"]))), 3)
                mut[pos] = [
                    rs_ov,
                    re_ov,
                    round(float(ov_span.get("confidence", mut[pos][2])), 3),
                    str(ov_span.get("method", "asr_rms_refined")),
                ]
                manual_positions.add(pos)

        for k_str, sp in (ch_ov.get("live_splits") or {}).items():
            idx_int = int(k_str)
            if idx_int in idx_to_pos:
                pos = idx_to_pos[idx_int]
                p1_s = float(sp["rel_start"]) if "rel_start" in sp else float(mut[pos][0])
                p1_e = float(sp["rel_end"]) if "rel_end" in sp else float(mut[pos][1])
                p1_s = round(max(0.0, min(max(0.0, max_t_r - 0.10), p1_s)), 3)
                p1_e = round(min(max_t_r, max(p1_s + 0.10, p1_e)), 3)
                mut[pos][0] = p1_s
                mut[pos][1] = p1_e
                manual_positions.add(pos)

                s2_rel = round(max(p1_e, min(max(0.0, max_t_r - 0.10), float(sp["second_rel_start"]))), 3)
                e2_rel = round(min(max_t_r, max(s2_rel + 0.10, float(sp["second_rel_end"]))), 3)
                if e2_rel <= s2_rel and s2_rel > 0.05:
                    s2_rel = round(max(0.0, e2_rel - 0.10), 3)
                abs_s2 = round(min(MASTER_MAX_CS, ch_start_abs + s2_rel), 3)
                abs_e2 = round(min(MASTER_MAX_CS, ch_start_abs + e2_rel), 3)
                split_meta[idx_int] = {
                    "first_part_ja": sp["first_part_ja"],
                    "first_part_zh": sp["first_part_zh"],
                    "second_part_ja": sp["second_part_ja"],
                    "second_part_zh": sp["second_part_zh"],
                    "second_rel_start": s2_rel,
                    "second_rel_end": e2_rel,
                    "second_abs_start": abs_s2,
                    "second_abs_end": abs_e2,
                    "is_climax": bool(sp.get("is_climax", False)),
                    "note": sp.get("note", ""),
                }

        # P1 fix: validate & enforce strict monotonicity and bounds AFTER Stage 2C overrides!
        if manual_positions:
            _enforce_monotonic_bounds(
                mut,
                max_t_eff,
                min_d=0.10,
                apply_readability_floor=False,
                priority_indices=manual_positions,
            )
            # Re-verify split part 2 does not overlap adjusted part 1 or next line
            for idx_int, sm in split_meta.items():
                pos = idx_to_pos[idx_int]
                p1_e = mut[pos][1]
                nxt_s = mut[pos + 1][0] if (pos + 1 < len(mut)) else max_t_r
                s2_rel = max(p1_e, sm["second_rel_start"])
                e2_rel = min(nxt_s, max_t_r, sm["second_rel_end"])
                if e2_rel <= s2_rel:
                    e2_rel = min(max_t_r, round(s2_rel + 0.10, 3))
                sm["second_rel_start"] = round(s2_rel, 3)
                sm["second_rel_end"] = round(e2_rel, 3)
                sm["second_abs_start"] = round(min(MASTER_MAX_CS, ch_start_abs + sm["second_rel_start"]), 3)
                sm["second_abs_end"] = round(min(MASTER_MAX_CS, ch_start_abs + sm["second_rel_end"]), 3)

        final_spans = [(float(x[0]), float(x[1]), float(x[2]), str(x[3])) for x in mut]

    # Diagnostic: unclaimed valid ASR segments (>=7 phonetic chars)
    claimed_mask = np.zeros(len(stream.chars), dtype=bool)
    for m in matched:
        if m is not None:
            claimed_mask[m.i : m.j] = True
    if len(stream.chars) > 0:
        for _, ov_span in (ch_ov.get("span_overrides") or {}).items():
            s_t, e_t = float(ov_span["rel_start"]), float(ov_span["rel_end"])
            claimed_mask |= (stream.t_start >= s_t - 0.20) & (stream.t_end <= e_t + 0.20)
        for ex in extra_live_lines:
            s_t, e_t = float(ex["rel_start"]), float(ex["rel_end"])
            claimed_mask |= (stream.t_start >= s_t - 0.20) & (stream.t_end <= e_t + 0.20)

    unclaimed_asr = []
    for seg in stream.valid_segments:
        c0, c1 = seg["char_start"], seg["char_end"]
        unclaimed_chars = int(np.sum(~claimed_mask[c0:c1]))
        if unclaimed_chars >= 7:
            unclaimed_asr.append(
                {
                    "start": round(seg["start"], 2),
                    "end": round(seg["end"], 2),
                    "text": seg["text"],
                    "unclaimed_phonetic_chars": unclaimed_chars,
                    "p90_vocal_db": round(env.p90_db(seg["start"], seg["end"]), 1),
                }
            )

    # Assemble output lines matching build_ass contract 1:1
    out_lines: list[dict[str, Any]] = []
    span_by_line = {align_indices[pos]: final_spans[pos] for pos in range(len(align_indices))}

    for i, ln in enumerate(lines):
        ln_idx = int(ln["idx"])
        if i in span_by_line:
            rs, re_, conf, meth = span_by_line[i]
            abs_s = round(min(MASTER_MAX_CS, ch_start_abs + rs), 3)
            abs_e = round(min(MASTER_MAX_CS, ch_start_abs + re_), 3)
            entry: dict[str, Any] = {
                "idx": ln_idx,
                "ja": ln["ja"],
                "zh": ln["zh"],
                "type": ln.get("type", "regular"),
                "rel_start": round(rs, 3),
                "rel_end": round(re_, 3),
                "abs_start": abs_s,
                "abs_end": abs_e,
                "confidence": round(conf, 3),
                "method": meth,
            }
            for extra_key in ("style", "speaker", "note"):
                if extra_key in ln:
                    entry[extra_key] = ln[extra_key]
            if ln_idx in split_meta:
                entry["live_split_second_part"] = split_meta[ln_idx]
            out_lines.append(entry)
        elif ln_idx in omitted_idxs and ln.get("type") != "sfx":
            entry_om: dict[str, Any] = {
                "idx": ln_idx,
                "ja": ln["ja"],
                "zh": ln["zh"],
                "type": ln.get("type", "regular"),
                "rel_start": None,
                "rel_end": None,
                "abs_start": None,
                "abs_end": None,
                "confidence": 0.0,
                "method": "live_omitted",
                "live_omitted": True,
            }
            for extra_key in ("style", "speaker", "note"):
                if extra_key in ln:
                    entry_om[extra_key] = ln[extra_key]
            out_lines.append(entry_om)
        else:
            out_lines.append(
                {
                    "idx": ln_idx,
                    "ja": ln["ja"],
                    "zh": ln["zh"],
                    "type": "sfx",
                    "rel_start": None,
                    "rel_end": None,
                    "abs_start": None,
                    "abs_end": None,
                    "confidence": 0.0,
                    "method": "skipped_sfx",
                }
            )

    # Optional verified live extra lines kept cleanly in separate field
    formatted_extra: list[dict[str, Any]] = []
    for ei, ex in enumerate(extra_live_lines):
        rs = round(max(0.0, min(max(0.0, song_max_t - 0.10), float(ex["rel_start"]))), 3)
        re_ = round(min(song_max_t, max(rs + 0.10, float(ex["rel_end"]))), 3)
        abs_s = round(min(MASTER_MAX_CS, ch_start_abs + rs), 3)
        abs_e = round(min(MASTER_MAX_CS, ch_start_abs + re_), 3)
        formatted_extra.append(
            {
                "extra_idx": ei,
                "ja": str(ex["ja"]),
                "zh": str(ex.get("zh", "")),
                "type": str(ex.get("type", "spoken")),
                "speaker": str(ex.get("speaker", "")),
                "rel_start": rs,
                "rel_end": re_,
                "abs_start": abs_s,
                "abs_end": abs_e,
                "method": str(ex.get("method", "live_adlib_verified")),
                "note": str(ex.get("note", "")),
            }
        )

    # Support sfx_events using cached raw chapter WAV & P0-guarded transient detector
    out_sfx = []
    for sfx in bilingual.get("sfx_events") or []:
        sfx_copy = dict(sfx)
        a_idx, b_idx = sfx.get("after_idx"), sfx.get("before_idx")
        if a_idx is not None and b_idx is not None:
            t_a = next((x["rel_end"] for x in out_lines if x["idx"] == a_idx and x["rel_end"] is not None), None)
            t_b = next((x["rel_start"] for x in out_lines if x["idx"] == b_idx and x["rel_start"] is not None), None)
            if t_a is not None and t_b is not None and t_b > t_a + 0.1:
                t_mid = 0.5 * (t_a + t_b)
                if raw_audio_cache is not None and (t_b - t_a) > 0.3:
                    ry, rsr = raw_audio_cache
                    i0 = max(0, int((t_a + 0.15) * rsr))
                    i1 = min(len(ry), int((t_b - 0.15) * rsr))
                    win = max(1, int(0.05 * rsr))
                    if i1 - i0 > win + 2:
                        seg_r = np.diff(ry[i0:i1])
                        if len(seg_r) > win:
                            cs = np.concatenate(([0.0], np.cumsum(seg_r.astype(np.float64) ** 2)))
                            peak_i = int(np.argmax(cs[win:] - cs[:-win]))
                            t_mid = (i0 + peak_i) / float(rsr)
                sfx_s = round(max(t_a, t_mid - 0.15), 3)
                sfx_e = round(min(t_b, sfx_s + 0.90), 3)
                sfx_copy.update(
                    {
                        "rel_start": sfx_s,
                        "rel_end": sfx_e,
                        "abs_start": round(min(MASTER_MAX_CS, ch_start_abs + sfx_s), 3),
                        "abs_end": round(min(MASTER_MAX_CS, ch_start_abs + sfx_e), 3),
                        "method": "sfx_acoustic_transient",
                    }
                )
        out_sfx.append(sfx_copy)

    # Built-in strict acoustic self-audit (now includes bleed_mask, adaptive silence_thresh & live_extra_lines)
    audit = self_audit_chapter(
        ch_id=ch_id,
        out_lines=out_lines,
        studio_times=studio_times,
        align_indices=align_indices,
        phonetics=phonetics,
        env=env,
        ch_start_abs=ch_start_abs,
        ch_dur=ch_dur,
        song_max_t=song_max_t,
        has_lrc=(lrc_stream is not None),
        extra_live_lines=formatted_extra,
    )

    direct_methods = {"asr_phonetic_dp", "asr_bracketed_dp", "asr_rms_refined", "fast_lrc_rms_refined"}
    island_methods = {"vocal_island_lrc", "vocal_island_rms", "lrc_rms_refined"}

    sung_lines = [x for x in out_lines if x["method"] not in ("skipped_sfx", "live_omitted") and x.get("rel_start") is not None]
    omitted_count = sum(1 for x in out_lines if x.get("live_omitted"))
    sung_total = max(1, len(sung_lines))
    direct_count = sum(1 for x in sung_lines if x["method"] in direct_methods)
    island_count = sum(1 for x in sung_lines if x["method"] in island_methods)
    sung_durs = [round(x["rel_end"] - x["rel_start"], 3) for x in sung_lines]
    mean_conf = round(float(np.mean([x["confidence"] for x in sung_lines])), 3) if sung_lines else 0.0

    title_ja = bilingual.get("title_ja") or bilingual.get("title_jp") or ch_meta.get("title", "")
    setlist_no = bilingual.get("setlist_no") or bilingual.get("track") or ch_meta.get("setlist_no", "")

    out_payload: dict[str, Any] = {
        "chapter": ch_id,
        "chapter_num": ch_num,
        "setlist_no": setlist_no,
        "slug": slug,
        "chapter_start_abs": round(ch_start_abs, 3),
        "chapter_end_abs": round(min(MASTER_MAX_CS, ch_end_abs), 3),
        "chapter_duration": round(ch_dur, 3),
        "song_max_t": round(song_max_t, 3),
        "title_ja": title_ja,
        "title_zh": bilingual.get("title_zh", ""),
        "credits_zh": bilingual.get("credits_zh") or bilingual.get("credits", ""),
        "lines": out_lines,
    }
    if bilingual.get("reading"):
        out_payload["reading"] = bilingual["reading"]
    if out_sfx:
        out_payload["sfx_events"] = out_sfx
    if formatted_extra:
        out_payload["live_extra_lines"] = formatted_extra
    if live_deviations:
        out_payload["live_deviations"] = live_deviations

    atomic_write_json(OUT_DIR / f"{ch_id}_aligned.json", out_payload)

    return {
        "chapter": ch_id,
        "setlist_no": setlist_no,
        "slug": slug,
        "title_ja": title_ja,
        "has_lrc": lrc_stream is not None,
        "total_lines": len(align_indices) + omitted_count,
        "sung_lines": len(sung_lines),
        "live_omitted": omitted_count,
        "live_extra_count": len(formatted_extra),
        "direct_matched": direct_count,
        "vocal_island_matched": island_count,
        "interpolated": len(sung_lines) - direct_count - island_count,
        "direct_ratio": round(direct_count / sung_total, 4),
        "acoustic_ratio": round((direct_count + island_count) / sung_total, 4),
        "mean_confidence": mean_conf,
        "min_duration": round(min(sung_durs), 3) if sung_durs else 0.0,
        "max_duration": round(max(sung_durs), 3) if sung_durs else 0.0,
        "first_line_rel": sung_lines[0]["rel_start"] if sung_lines else None,
        "last_line_rel": sung_lines[-1]["rel_end"] if sung_lines else None,
        "song_max_t": round(song_max_t, 3),
        "chapter_duration": round(ch_dur, 3),
        "vocal_p95_db": round(env.p95_db, 1),
        "live_deviations": live_deviations,
        "self_audit": audit,
        "unclaimed_asr": unclaimed_asr,
    }


def _build_report_summary(reports: list[dict[str, Any]], wall_sec: float) -> dict[str, Any]:
    tot_sung = sum(r["sung_lines"] for r in reports)
    tot_omit = sum(r["live_omitted"] for r in reports)
    tot_dir = sum(r["direct_matched"] for r in reports)
    tot_vi = sum(r["vocal_island_matched"] for r in reports)
    tot_sil = sum(len(r["self_audit"]["silent_hallucinations"]) for r in reports)
    tot_lead = sum(len(r["self_audit"]["lead_over_2s"]) for r in reports)
    tot_trail = sum(len(r["self_audit"]["trail_over_2s"]) for r in reports)
    tot_igap = sum(len(r["self_audit"]["internal_over_2s"]) for r in reports)
    tot_ov = sum(len(r["self_audit"]["overlaps"]) for r in reports)
    tot_oob = sum(len(r["self_audit"]["oob"]) for r in reports)
    tot_fz = sum(len(r["self_audit"]["forbidden_zone"]) for r in reports)
    tot_jmp = sum(len(r["self_audit"]["lrc_delta_jumps"]) for r in reports)
    tot_comp = sum(len(r["self_audit"]["over_compressed"]) for r in reports)
    tot_str = sum(len(r["self_audit"]["abnormally_stretched"]) for r in reports)
    tot_cint = sum(len(r["self_audit"]["consecutive_interpolated_runs"]) for r in reports)

    return {
        "concert": CONCERT_TITLE,
        "master_duration_sec": MASTER_DURATION_SEC,
        "master_max_cs": MASTER_MAX_CS,
        "wall_sec": round(wall_sec, 2),
        "songs_aligned": len(reports),
        "total_bilingual_lines": sum(r["total_lines"] for r in reports),
        "total_sung_lines": tot_sung,
        "total_live_omitted_lines": tot_omit,
        "total_direct_matched": tot_dir,
        "total_vocal_island": tot_vi,
        "total_interpolated": sum(r["interpolated"] for r in reports),
        "overall_direct_ratio": round(tot_dir / max(1, tot_sung), 4),
        "overall_acoustic_ratio": round((tot_dir + tot_vi) / max(1, tot_sung), 4),
        "overall_mean_confidence": round(float(np.mean([r["mean_confidence"] for r in reports])), 3) if reports else 0.0,
        "self_audit_totals": {
            "all_strict_pass": all(r["self_audit"]["strict_rms_pass"] for r in reports),
            "silent_hallucinations": tot_sil,
            "lead_over_2s": tot_lead,
            "trail_over_2s": tot_trail,
            "internal_over_2s": tot_igap,
            "overlaps": tot_ov,
            "oob": tot_oob,
            "forbidden_zone": tot_fz,
            "lrc_delta_jumps": tot_jmp,
            "over_compressed": tot_comp,
            "abnormally_stretched": tot_str,
            "consecutive_interpolated_runs": tot_cint,
        },
        "chapters": reports,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage 2 song alignment + 20ms RMS refinement + guitar-bleed & short-shout guards."
    )
    parser.add_argument("--proj-dir", type=Path, required=True, help="Concert project directory on D: drive.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional explicit path to manifest.json.")
    parser.add_argument("--asr-dir", type=Path, default=None, help="Optional explicit directory for chXX_asr.json.")
    parser.add_argument("--trans-dir", type=Path, default=None, help="Optional explicit directory for chXX_bilingual.json.")
    parser.add_argument("--lrc-dir", type=Path, default=None, help="Optional explicit directory for .lrc files.")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any aligned chapter fails strict RMS audit or 0 songs align.")
    parser.add_argument("chapters", nargs="*", help="Optional chapter IDs. Default: all songs from manifest.json.")
    args = parser.parse_args()

    configure_project(
        args.proj_dir,
        manifest_path=args.manifest,
        asr_dir=args.asr_dir,
        trans_dir=args.trans_dir,
        lrc_dir=args.lrc_dir,
    )

    t0 = time.perf_counter()
    manifest, _ = load_manifest(BASE_DIR, explicit=EXPLICIT_MANIFEST)
    songs = [c for c in (manifest.get("chapters") or []) if is_song_chapter(c)]
    if args.chapters:
        want_raw = {c.strip() for c in args.chapters if c.strip()}
        want_norm = {normalize_chapter_id(c) for c in want_raw}
        songs = [
            c
            for c in songs
            if str(c.get("chapter_id") or c.get("id") or "").strip() in want_raw
            or normalize_chapter_id(c.get("chapter_id") or c.get("id")) in want_norm
        ]

    overrides_all = read_json(OVERRIDES_PATH) if OVERRIDES_PATH.exists() else {}
    fast_lrc_p = OUT_DIR / "fast_lrc_report.json"
    fast_lrc_map: dict[str, dict[str, Any]] = {}
    if fast_lrc_p.exists():
        try:
            fl_rep = read_json(fast_lrc_p)
            for r in fl_rep.get("evaluated", []):
                if r.get("fast_lrc_eligible") and r.get("median_offset_sec") is not None:
                    cid_raw = str(r["chapter_id"]).strip()
                    fast_lrc_map[cid_raw] = r
                    cid_norm = normalize_chapter_id(cid_raw)
                    if cid_norm:
                        fast_lrc_map[cid_norm] = r
        except Exception as exc:
            print(
                f"[align_lyrics] WARNING: Failed to parse {fast_lrc_p} ({exc}); ignoring fast-LRC report.",
                file=sys.stderr,
            )
            fast_lrc_map = {}

    reports: list[dict[str, Any]] = []
    for ch_meta in songs:
        raw_cid = str(ch_meta.get("chapter_id") or ch_meta["id"]).strip()
        ch_id = normalize_chapter_id(raw_cid) or raw_cid
        slug = str(ch_meta.get("slug") or "")

        voc_p = VOCALS_DIR / f"{ch_id}_vocals.wav"
        if not voc_p.exists() and raw_cid != ch_id:
            alt_voc = VOCALS_DIR / f"{raw_cid}_vocals.wav"
            if alt_voc.exists():
                voc_p = alt_voc
        if not voc_p.exists():
            print(f"[SKIP] {ch_id}: vocals WAV not ready ({voc_p}).", flush=True)
            continue

        bi_p = resolve_bilingual_path(ch_id, slug=slug)
        if bi_p is None:
            print(f"[SKIP] {ch_id}: bilingual JSON not ready.", flush=True)
            continue

        fast_entry = fast_lrc_map.get(ch_id) or fast_lrc_map.get(raw_cid)
        asr_p = resolve_asr_path(ch_id, "_asr.json")
        if (asr_p is None or not asr_p.exists()) and fast_entry is None:
            print(f"[SKIP] {ch_id}: ASR JSON not ready (and not fast-LRC eligible).", flush=True)
            continue

        rep = align_song_chapter(ch_meta, overrides_all, fast_lrc_entry=fast_entry)
        reports.append(rep)
        au = rep["self_audit"]
        status = "PASS" if au["strict_rms_pass"] else "AUDIT_WARN"
        lrc_tag = "LRC" if rep["has_lrc"] else "NO-LRC"
        span_s = f"{rep['first_line_rel']:.1f}" if rep["first_line_rel"] is not None else "None"
        span_e = f"{rep['last_line_rel']:.1f}" if rep["last_line_rel"] is not None else "None"
        print(
            f"[{status}] {ch_id} ({rep['setlist_no']} {rep['title_ja']} | {lrc_tag}): "
            f"direct {rep['direct_matched']}/{rep['sung_lines']} ({rep['direct_ratio']*100:.1f}%), "
            f"isl={rep['vocal_island_matched']}, interp={rep['interpolated']}, omit={rep['live_omitted']}, "
            f"span=[{span_s}..{span_e}/{rep['song_max_t']:.1f}s], "
            f"sil={len(au['silent_hallucinations'])}, L/T/G={len(au['lead_over_2s'])}/{len(au['trail_over_2s'])}/{len(au['internal_over_2s'])}, "
            f"jmp={len(au['lrc_delta_jumps'])}, comp={len(au['over_compressed'])}, c_int={len(au['consecutive_interpolated_runs'])}, "
            f"uncl={len(rep['unclaimed_asr'])}",
            flush=True,
        )

    report_path = OUT_DIR / "alignment_report.json"
    if reports:
        if not args.chapters:
            summary = _build_report_summary(reports, time.perf_counter() - t0)
            atomic_write_json(report_path, summary)
            totals = summary["self_audit_totals"]
            print(
                f"\n[REPORT] Saved alignment_report.json in {summary['wall_sec']:.1f}s | "
                f"songs={len(reports)}/{len(songs)}, direct={summary['overall_direct_ratio']*100:.1f}%, "
                f"acoustic={summary['overall_acoustic_ratio']*100:.1f}%, "
                f"strict_pass={totals['all_strict_pass']} "
                f"(sil={totals['silent_hallucinations']}, L/T/G={totals['lead_over_2s']}/{totals['trail_over_2s']}/{totals['internal_over_2s']}, "
                f"ov={totals['overlaps']}, oob={totals['oob']}, fz={totals['forbidden_zone']}, "
                f"jmp={totals['lrc_delta_jumps']}, comp={totals['over_compressed']}, str={totals['abnormally_stretched']}, "
                f"c_int={totals['consecutive_interpolated_runs']})",
                flush=True,
            )
        elif report_path.exists():
            # Keep existing alignment_report.json fresh on partial chapter re-runs
            try:
                prev_rep = read_json(report_path)
                prev_chs = prev_rep.get("chapters") if isinstance(prev_rep, dict) else None
                if isinstance(prev_chs, list):
                    updated_by_ch = {r["chapter"]: r for r in reports}
                    merged_chs = [updated_by_ch.pop(c.get("chapter"), c) for c in prev_chs]
                    merged_chs.extend(updated_by_ch.values())
                    summary = _build_report_summary(merged_chs, time.perf_counter() - t0)
                    atomic_write_json(report_path, summary)
            except Exception as exc:
                print(
                    f"[align_lyrics] WARNING: Could not refresh existing {report_path} ({exc}).",
                    file=sys.stderr,
                )

    if args.strict:
        if not reports:
            print("[STRICT_FAIL] Zero song chapters aligned.", file=sys.stderr)
            return 1
        if not all(r["self_audit"]["strict_rms_pass"] for r in reports):
            print("[STRICT_FAIL] One or more chapters failed strict RMS self-audit.", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
