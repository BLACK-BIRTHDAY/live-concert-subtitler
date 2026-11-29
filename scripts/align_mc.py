#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""MC Boundary Tightening, De-Overlap, Song-Guard & Clamping for Live Concert Subtitler.

Reads:
  - <proj>/audio/manifest.json                        (`mc_segments` or `type == "mc"` chapters)
  - <proj>/translations/mc_bilingual.json             (or --input)
  - <proj>/mc_asr/*_whisper_mc.json                   (primary; fallbacks: --mc-asr-dir, audio/mc_asr, colab_out/mc)
  - <proj>/audio/vocals_16k/, mc_clips/, chapters_16k/ (20ms speech RMS envelope)
  - <proj>/align/chXX_aligned.json                    (song-end guard including split p2 & live_extra_lines)
  - <proj>/align/mc_overrides.json                    (optional manual skip / span overrides)

Writes (EXCLUSIVELY under <proj>/align/):
  - <proj>/align/mc_aligned.json
  - <proj>/align/mc_alignment_report.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import math
import re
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
    find_manifest_path,
    load_manifest,
    meta_abs_start,
    meta_abs_start_opt,
    meta_duration,
    normalize_chapter_id,
    read_json,
    setup_d_drive_env,
)
from lib_rms import (
    compute_rms_envelope as lib_compute_rms_envelope,
    estimate_p95_db,
    frame_at as rms_frame_at,
    load_mono_16k,
    span_silence_metrics,
)

BASE_DIR = Path.cwd()
MANIFEST_PATH = BASE_DIR / "audio" / "manifest.json"
AUDIO_DIR = BASE_DIR / "audio"
VOCALS_DIR = AUDIO_DIR / "vocals_16k"
RAW_DIR = AUDIO_DIR / "chapters_16k"
MC_ASR_DIR = BASE_DIR / "mc_asr"
COLAB_MC_DIR = AUDIO_DIR / "mc_asr"
COLAB_VOC_FLAC_DIR = AUDIO_DIR / "vocals_16k"
TRANS_PATH = BASE_DIR / "translations" / "mc_bilingual.json"
OUT_PATH = BASE_DIR / "align" / "mc_aligned.json"
REPORT_PATH = BASE_DIR / "align" / "mc_alignment_report.json"
MC_OVERRIDES_PATH = BASE_DIR / "align" / "mc_overrides.json"

EXPLICIT_MANIFEST: Path | None = None
EXPLICIT_MC_ASR_DIR: Path | None = None

MASTER_DURATION_SEC = 7200.0
MASTER_MAX_CS = 7200.0
CONCERT_TITLE = "LIVE CONCERT"

_MC_LABEL_PREFIX_RE = re.compile(r"^(MC\d+)\b", re.IGNORECASE)


def configure_mc_project(
    proj_dir: Path,
    *,
    manifest_path: Path | None = None,
    mc_asr_dir: Path | None = None,
) -> None:
    global BASE_DIR, MANIFEST_PATH, AUDIO_DIR, VOCALS_DIR, RAW_DIR
    global MC_ASR_DIR, COLAB_MC_DIR, COLAB_VOC_FLAC_DIR
    global TRANS_PATH, OUT_PATH, REPORT_PATH, MC_OVERRIDES_PATH
    global EXPLICIT_MANIFEST, EXPLICIT_MC_ASR_DIR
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
    EXPLICIT_MC_ASR_DIR = mc_asr_dir.resolve() if mc_asr_dir is not None else None

    MANIFEST_PATH = find_manifest_path(BASE_DIR, explicit=EXPLICIT_MANIFEST)
    AUDIO_DIR = BASE_DIR / "audio"
    VOCALS_DIR = AUDIO_DIR / "vocals_16k"
    RAW_DIR = AUDIO_DIR / "chapters_16k"
    MC_ASR_DIR = EXPLICIT_MC_ASR_DIR or (BASE_DIR / "mc_asr")
    COLAB_MC_DIR = AUDIO_DIR / "mc_asr"
    COLAB_VOC_FLAC_DIR = AUDIO_DIR / "vocals_16k"
    TRANS_PATH = BASE_DIR / "translations" / "mc_bilingual.json"
    OUT_PATH = BASE_DIR / "align" / "mc_aligned.json"
    REPORT_PATH = BASE_DIR / "align" / "mc_alignment_report.json"
    MC_OVERRIDES_PATH = BASE_DIR / "align" / "mc_overrides.json"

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


def compute_rms_envelope(wav_path: Path, hop_sec: float = 0.02, win_sec: float = 0.04) -> dict[str, Any]:
    y, sr = load_mono_16k(wav_path)
    dur = len(y) / float(sr) if sr > 0 else 0.0
    times, rms_db = lib_compute_rms_envelope(y, sr=sr, hop_sec=hop_sec, win_sec=win_sec)
    p95_db = estimate_p95_db(rms_db)
    active_thresh = max(p95_db - 22.0, -42.0)
    onset_thresh = max(p95_db - 18.0, -39.0)
    return {
        "times": times,
        "rms_db": rms_db,
        "hop_sec": hop_sec,
        "win_sec": win_sec,
        "duration": dur,
        "p95_db": p95_db,
        "active_thresh": active_thresh,
        "onset_thresh": onset_thresh,
    }


def frame_at(env: dict[str, Any], t: float) -> int:
    return rms_frame_at(
        t,
        len(env["rms_db"]),
        hop_sec=float(env.get("hop_sec", 0.02)),
        win_sec=float(env.get("win_sec", 0.04)),
    )


def slice_metrics(env: dict[str, Any], t0: float, t1: float, db_thresh: float = -42.0) -> dict[str, Any]:
    wav_dur = float(env.get("duration", 0.0))
    wav_oob = (wav_dur <= 0.0) or (t1 <= 0.0) or (t0 >= wav_dur) or (t0 < -0.5) or (t1 > wav_dur + 0.5)
    hop_sec = float(env.get("hop_sec", 0.02))
    m_main = span_silence_metrics(env["rms_db"], env["times"], t0, t1, db_thresh=db_thresh, hop_sec=hop_sec)
    m_45 = span_silence_metrics(env["rms_db"], env["times"], t0, t1, db_thresh=-45.0, hop_sec=hop_sec)
    return {
        "p90_db": round(m_main["p90_db"], 1),
        "sil45": round(m_45["silent_ratio"], 3),
        "lead": round(m_main["lead_silent"], 2),
        "trail": round(m_main["trail_silent"], 2),
        "igap": round(m_main["max_internal_gap"], 2),
        "wav_oob": wav_oob,
    }


def _is_full_chapter_wav(path: Path, ch_id: str, norm_ch: str) -> bool:
    """Determine whether ``path`` represents a full-chapter audio file rather than a clipped MC segment."""
    stem_l = path.stem.lower()
    parent_l = path.parent.name.lower()
    ch_stems = {s.lower() for s in (ch_id, norm_ch) if s}
    if not ch_stems:
        return False
    if parent_l == "chapters_16k":
        return True
    if stem_l in ch_stems:
        return True
    if any(stem_l == f"{cs}_vocals" for cs in ch_stems):
        return True
    return False


def _ch_start_sec(ch_id: str, ch_map: dict[str, dict[str, Any]], fallback: float) -> float:
    ch_meta = ch_map.get(ch_id) or ch_map.get(normalize_chapter_id(ch_id))
    if isinstance(ch_meta, dict):
        v = meta_abs_start_opt(ch_meta, ch_map=ch_map)
        if v is not None:
            return v
    return fallback


def resolve_mc_audio(mc_meta: dict[str, Any], ch_map: dict[str, dict[str, Any]]) -> tuple[Path | None, float]:
    """Return ``(wav_path, wav_abs_start_sec)`` for an MC segment."""
    mc_id = str(mc_meta.get("mc_id") or mc_meta.get("id") or "").strip()
    ch_id = str(mc_meta.get("chapter_id") or "").strip()
    norm_ch = normalize_chapter_id(ch_id)
    noisy = bool(mc_meta.get("noisy", False))
    seg_abs_start = meta_abs_start(mc_meta, ch_map=ch_map)
    ch_start = _ch_start_sec(ch_id, ch_map, seg_abs_start)

    candidates: list[tuple[Path, float]] = []

    # 1. Separated vocal file for noisy MCs (prefers MC-clip vocal stem, falls back to chapter vocal stem)
    if noisy:
        seen_stems: set[str] = set()
        for stem in (mc_id, mc_id.lower(), ch_id, norm_ch):
            if not stem or stem in seen_stems:
                continue
            seen_stems.add(stem)
            is_ch_stem = bool(ch_id) and stem.lower() in {ch_id.lower(), norm_ch.lower()} and stem.lower() != mc_id.lower()
            base_t = ch_start if is_ch_stem else seg_abs_start
            candidates.append((VOCALS_DIR / f"{stem}_vocals.wav", base_t))
            candidates.append((COLAB_VOC_FLAC_DIR / f"{stem}_vocals.flac", base_t))

    # 2. Explicit audio path in manifest mc_meta (may be relative to BASE_DIR or AUDIO_DIR)
    for key in ("wav_16k_path", "wav_path", "audio_path", "clip_wav", "file"):
        val = mc_meta.get(key)
        if val:
            p = Path(str(val))
            resolved_cands = [p] if p.is_absolute() else [BASE_DIR / p, AUDIO_DIR / p]
            for rp in resolved_cands:
                base_t = ch_start if _is_full_chapter_wav(rp, ch_id, norm_ch) else seg_abs_start
                candidates.append((rp, base_t))

    # 3. Boundary-aware search under audio/ (so "mc1" NEVER matches "mc10.wav"!)
    if mc_id and AUDIO_DIR.exists():
        mc_pat = re.compile(rf"(?:^|[^a-z0-9]){re.escape(mc_id.lower())}(?:[^a-z0-9]|$)", re.IGNORECASE)
        matched_clips: list[tuple[int, Path]] = []
        for p in sorted(AUDIO_DIR.rglob("*.wav")):
            if mc_pat.search(p.stem):
                # Prefer mc_clips / dedicated clip files over full chapters_16k; skip vocals unless noisy
                if p.parent.name.lower() == "vocals_16k" and not noisy:
                    continue
                prio = 0 if p.parent.name.lower() == "mc_clips" else (2 if p.parent.name.lower() == "chapters_16k" else 1)
                matched_clips.append((prio, p))
        matched_clips.sort(key=lambda item: (item[0], str(item[1])))
        for _, p in matched_clips:
            base_t = ch_start if _is_full_chapter_wav(p, ch_id, norm_ch) else seg_abs_start
            candidates.append((p, base_t))

    # 4. Fallback to full chapter 16k WAV
    for cid in (ch_id, norm_ch):
        if cid and (RAW_DIR / f"{cid}.wav").exists():
            candidates.append((RAW_DIR / f"{cid}.wav", ch_start))
            break

    for p, base_abs in candidates:
        try:
            if p.exists() and p.stat().st_size > 1024:
                return p, base_abs
        except OSError:
            continue
    return None, seg_abs_start


def load_mc_whisper_words(
    mc_meta: dict[str, Any],
    ch_map: dict[str, dict[str, Any]],
) -> tuple[list[tuple[float, float, str]], Path | None]:
    """Return ``(word_list_abs_sec, loaded_json_path)`` with clear handoff logging."""
    mc_id = str(mc_meta.get("mc_id") or mc_meta.get("id") or "").strip()
    ch_id = str(mc_meta.get("chapter_id") or "").strip()
    norm_ch = normalize_chapter_id(ch_id)
    colab_id = str(mc_meta.get("colab_id") or mc_id).strip()

    seg_abs_start = meta_abs_start(mc_meta, ch_map=ch_map)
    ch_start = _ch_start_sec(ch_id, ch_map, seg_abs_start)

    # Search directories in canonical precedence: explicit --mc-asr-dir -> <proj>/mc_asr -> <proj>/audio/mc_asr -> colab_out/mc
    search_dirs: list[Path] = []
    seen_dirs: set[str] = set()

    def _add_dir(d: Path) -> None:
        key = str(d.resolve()).lower()
        if key not in seen_dirs:
            seen_dirs.add(key)
            search_dirs.append(d)

    if EXPLICIT_MC_ASR_DIR is not None:
        _add_dir(EXPLICIT_MC_ASR_DIR)
    _add_dir(BASE_DIR / "mc_asr")
    _add_dir(AUDIO_DIR / "mc_asr")
    _add_dir(BASE_DIR / "colab_out" / "mc")

    cands: list[tuple[Path, float]] = []
    exp_w = mc_meta.get("expected_colab_whisper_json")
    if exp_w:
        p = Path(str(exp_w))
        rp = p if p.is_absolute() else (BASE_DIR / p)
        base_t = ch_start if (ch_id and rp.stem.lower().startswith(f"{ch_id.lower()}_") and ch_id.lower() != mc_id.lower()) else seg_abs_start
        cands.append((rp, base_t))

    seg_stems: list[str] = []
    for st in (colab_id, mc_id, mc_id.lower()):
        if st and st not in seg_stems:
            seg_stems.append(st)

    ch_stems: list[str] = []
    for st in (ch_id, norm_ch):
        if st and st not in seg_stems and st not in ch_stems:
            ch_stems.append(st)

    for d in search_dirs:
        for st in seg_stems:
            cands.append((d / f"{st}_whisper_mc.json", seg_abs_start))
        for st in ch_stems:
            # P0 fix: chapter-relative {ch_id}_whisper_mc.json uses ch_start, NOT seg_abs_start!
            cands.append((d / f"{st}_whisper_mc.json", ch_start))

    found: tuple[Path, float] | None = None
    for cp, base_t in cands:
        if cp.exists():
            found = (cp, base_t)
            break

    if found is None:
        searched_str = ", ".join(str(d) for d in search_dirs)
        print(f"[mc-asr] {mc_id or ch_id}: MISSING whisper MC JSON (searched: {searched_str})", flush=True)
        return [], None

    found_p, time_base = found
    data = read_json(found_p)
    words: list[tuple[float, float, str]] = []
    for seg in data.get("segments") or []:
        for w in seg.get("words") or []:
            ws, we = float(w["start"]), float(w["end"])
            if we > ws:
                words.append((time_base + ws, time_base + we, str(w.get("word", ""))))
    words.sort(key=lambda x: (x[0], x[1]))
    print(
        f"[mc-asr] {mc_id or ch_id}: loaded {len(words)} words from {found_p} (base={time_base:.2f}s)",
        flush=True,
    )
    return words, found_p


def flatten_mc_bilingual(data: Any) -> list[dict[str, Any]]:
    """Accept flat list, {'segments': [...]}, {'lines': [...]}, or {'mcs': [{'segments': [...]}]}."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if isinstance(data.get("segments"), list):
            return data["segments"]
        if isinstance(data.get("lines"), list):
            return data["lines"]
        out: list[dict[str, Any]] = []
        for key in ("mcs", "mc_segments", "groups", "chapters"):
            if isinstance(data.get(key), list):
                for grp in data[key]:
                    gid = grp.get("mc_id") or grp.get("id") or ""
                    gch = grp.get("chapter_id") or grp.get("chapter") or ""
                    for item in (grp.get("segments") or grp.get("lines") or []):
                        c = dict(item)
                        if gid and not c.get("mc_id"):
                            c["mc_id"] = gid
                        if gch and not c.get("chapter_id"):
                            c["chapter_id"] = gch
                        out.append(c)
                if out:
                    return out
    return []


def tighten_group(
    rows: list[dict[str, Any]],
    env: dict[str, Any] | None,
    wav_abs_start: float,
    win_abs_start: float,
    win_abs_end: float,
    whisper_words_abs: list[tuple[float, float, str]],
) -> list[dict[str, Any]]:
    min_abs = max(0.0, win_abs_start)
    max_abs = min(MASTER_MAX_CS, win_abs_end)
    if env is not None:
        max_abs = min(max_abs, wav_abs_start + env["duration"])
    if max_abs <= min_abs + 0.10:
        print(
            f"[align_mc] WARNING: Degenerate MC window [{min_abs:.2f}, {max_abs:.2f}]; falling back to MASTER_MAX_CS cap.",
            file=sys.stderr,
        )
        max_abs = min(MASTER_MAX_CS, max(min_abs + 0.50, win_abs_end))

    active = [r for r in rows if not r["skip"] and (r["ja"] or r["zh"])]
    active.sort(key=lambda r: (r["abs_start"], r["abs_end"], r["pos"]))

    if env is not None and len(env["rms_db"]) > 0:
        act_thr = env["active_thresh"]
        ons_thr = env["onset_thresh"]

        # 1. Snap touching boundaries to RMS breath dip + Whisper word gap
        for i in range(len(active) - 1):
            cur, nxt = active[i], active[i + 1]
            if abs(nxt["abs_start"] - cur["abs_end"]) <= 0.15:
                bnd = 0.5 * (cur["abs_end"] + nxt["abs_start"])
                lo = max(cur["abs_start"] + 0.45, bnd - 0.45, min_abs)
                hi = min(nxt["abs_end"] - 0.45, bnd + 0.45, max_abs)
                if hi > lo + 0.08:
                    f_lo = frame_at(env, lo - wav_abs_start)
                    f_hi = frame_at(env, hi - wav_abs_start)
                    best_t = bnd
                    best_db = float(env["rms_db"][frame_at(env, bnd - wav_abs_start)])
                    if f_hi > f_lo:
                        dip_f = f_lo + int(np.argmin(env["rms_db"][f_lo : f_hi + 1]))
                        dip_db = float(env["rms_db"][dip_f])
                        if dip_db + 4.0 < best_db:
                            best_t = wav_abs_start + float(env["times"][dip_f])
                            best_db = dip_db
                    for wi in range(len(whisper_words_abs) - 1):
                        gap_mid = 0.5 * (whisper_words_abs[wi][1] + whisper_words_abs[wi + 1][0])
                        if lo <= gap_mid <= hi and abs(gap_mid - best_t) <= 0.18:
                            if whisper_words_abs[wi + 1][0] - whisper_words_abs[wi][1] >= 0.08:
                                best_t = gap_mid
                                break
                    best_t = max(lo, min(hi, best_t))
                    cur["abs_end"] = round(best_t, 3)
                    nxt["abs_start"] = round(best_t, 3)

        # 2. Trim lead/trail dead air via 20ms RMS
        for i, r in enumerate(active):
            s = max(min_abs, min(r["abs_start"], max(min_abs, max_abs - 0.15)))
            e = min(max_abs, max(s + 0.15, r["abs_end"]))
            prev_e = active[i - 1]["abs_end"] if i > 0 else min_abs
            next_s = active[i + 1]["abs_start"] if i + 1 < len(active) else max_abs

            fs = frame_at(env, s - wav_abs_start)
            fe = frame_at(env, e - wav_abs_start)
            if fe > fs:
                sl = env["rms_db"][fs : fe + 1]
                act = np.flatnonzero(sl >= act_thr)
                if len(act) == 0:
                    act = np.flatnonzero(sl >= -44.0)
                if len(act) > 0:
                    first_a, last_a = int(act[0]), int(act[-1])
                    lead_sil = first_a * env["hop_sec"]
                    trail_sil = (len(sl) - 1 - last_a) * env["hop_sec"]
                    if lead_sil > 0.30:
                        s = max(prev_e, min(e - 0.45, wav_abs_start + float(env["times"][fs + first_a]) - 0.08))
                        s = min(s, e - 0.15)
                    if trail_sil > 0.40:
                        e = max(s + 0.45, wav_abs_start + float(env["times"][fs + last_a]) + 0.20)
                        e = min(max_abs, e)

                fs2 = frame_at(env, s - wav_abs_start)
                if env["rms_db"][fs2] >= ons_thr and s > prev_e + 0.06:
                    s = max(prev_e, s - 0.06)
                fe2 = frame_at(env, e - wav_abs_start)
                if env["rms_db"][fe2] >= act_thr and next_s - e > 0.15:
                    lim_ext = min(next_s - 0.03, e + 1.2, max_abs)
                    f_lim = frame_at(env, lim_ext - wav_abs_start)
                    if f_lim > fe2:
                        below = env["rms_db"][fe2 : f_lim + 1] < act_thr
                        consec = 0
                        drop_f = None
                        for bi, is_b in enumerate(below):
                            if is_b:
                                consec += 1
                                if consec >= 10:
                                    drop_f = fe2 + bi - consec + 1
                                    break
                            else:
                                consec = 0
                        if drop_f is not None:
                            e = min(lim_ext, wav_abs_start + float(env["times"][drop_f]) + 0.16)
                        else:
                            e = min(lim_ext, e + 0.60)

            s_clamped = max(min_abs, min(s, max(min_abs, max_abs - 0.15)))
            e_clamped = min(max_abs, max(s_clamped + 0.25, e))
            if e_clamped <= s_clamped:
                e_clamped = min(max_abs, s_clamped + 0.15)
            r["abs_start"] = round(s_clamped, 3)
            r["abs_end"] = round(e_clamped, 3)
    else:
        for r in active:
            s_c = max(min_abs, min(r["abs_start"], max(min_abs, max_abs - 0.15)))
            e_c = min(max_abs, max(s_c + 0.25, r["abs_end"]))
            r["abs_start"] = round(s_c, 3)
            r["abs_end"] = round(e_c, 3)

    return rows


def _parse_mc_overrides(
    overrides: dict[str, Any],
    has_idx_collision: bool,
) -> tuple[set[tuple[str, int]], set[int], dict[tuple[str, int], dict[str, Any]], dict[int, dict[str, Any]]]:
    """Parse ``mc_overrides.json`` keyed by ``(mc_id.upper(), orig_idx)`` or unambiguous index.

    Supports:
      - ``skip`` items: ``"MC2:3"``, ``["MC2", 3]``, ``{"mc_id": "MC2", "idx": 3}``, or bare ``3``
      - ``span_overrides`` keys: ``"MC2:3"`` or bare ``"3"``
      - Optional nested ``by_mc: {"MC2": {"skip": [...], "span_overrides": {...}}}``
    """
    skip_keyed: set[tuple[str, int]] = set()
    skip_bare: set[int] = set()
    span_keyed: dict[tuple[str, int], dict[str, Any]] = {}
    span_bare: dict[int, dict[str, Any]] = {}

    warned_bare = False

    def _warn_bare() -> None:
        nonlocal warned_bare
        if has_idx_collision and not warned_bare:
            warned_bare = True
            print(
                "[align_mc] WARNING: Duplicate per-MC idx values detected in mc_bilingual.json; "
                "bare numeric overrides are matched against global post-flatten index. "
                "Prefer 'MCx:idx' keys in mc_overrides.json.",
                file=sys.stderr,
            )

    for entry in overrides.get("skip") or []:
        if isinstance(entry, dict) and "mc_id" in entry and "idx" in entry:
            skip_keyed.add((str(entry["mc_id"]).strip().upper(), int(entry["idx"])))
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            skip_keyed.add((str(entry[0]).strip().upper(), int(entry[1])))
        elif isinstance(entry, str) and ":" in entry:
            mc_part, idx_part = entry.split(":", 1)
            skip_keyed.add((mc_part.strip().upper(), int(idx_part.strip())))
        else:
            _warn_bare()
            skip_bare.add(int(entry))

    for k_str, ov in (overrides.get("span_overrides") or {}).items():
        if ":" in str(k_str):
            mc_part, idx_part = str(k_str).split(":", 1)
            span_keyed[(mc_part.strip().upper(), int(idx_part.strip()))] = ov
        else:
            _warn_bare()
            span_bare[int(k_str)] = ov

    for mc_k, sub_ov in (overrides.get("by_mc") or {}).items():
        if not isinstance(sub_ov, dict):
            continue
        mc_u = str(mc_k).strip().upper()
        for x in sub_ov.get("skip") or []:
            skip_keyed.add((mc_u, int(x)))
        for ik, ov in (sub_ov.get("span_overrides") or {}).items():
            span_keyed[(mc_u, int(ik))] = ov

    return skip_keyed, skip_bare, span_keyed, span_bare


def _enforce_global_mc_bounds(active_all: list[dict[str, Any]], min_d: float = 0.45) -> None:
    """Enforce zero-overlap, per-MC ``[win_start, win_end]``, and integer-ms ``MASTER_MAX_CS`` back-shift."""
    N = len(active_all)
    if N == 0:
        return
    max_ms = max(N, int(math.floor(MASTER_MAX_CS * 1000.0)))
    max_t_r = max_ms / 1000.0

    # Clamp each cue within its per-MC window [win_start, win_end] (and [0, max_t_r])
    for r in active_all:
        lo_b = max(0.0, float(r.get("_win_start", 0.0)))
        hi_b = min(max_t_r, float(r.get("_win_end", max_t_r)))
        if hi_b <= lo_b + 0.10:
            hi_b = max_t_r
            lo_b = min(lo_b, max(0.0, hi_b - 0.10))
        r["_lo_b"] = lo_b
        r["_hi_b"] = hi_b
        s = max(lo_b, min(float(r["abs_start"]), max(lo_b, hi_b - min(min_d, hi_b - lo_b))))
        e = max(s + min(0.25, max(0.05, hi_b - s)), min(float(r["abs_end"]), hi_b))
        r["abs_start"] = round(s, 3)
        r["abs_end"] = round(e, 3)

    # Resolve overlaps while respecting per-MC [win_start, win_end] boundaries
    for i in range(1, N):
        prev, r = active_all[i - 1], active_all[i]
        if r["abs_start"] < prev["abs_end"]:
            ps, pe = prev["abs_start"], prev["abs_end"]
            cs, ce = r["abs_start"], r["abs_end"]
            lo_r = r["_lo_b"]
            hi_p = prev["_hi_b"]
            mid = 0.5 * (pe + cs)
            lo = max(ps + min_d, lo_r)
            hi = min(ce - min_d, hi_p)
            if lo <= hi:
                sp = round(max(lo, min(hi, mid)), 3)
                prev["abs_end"] = sp
                r["abs_start"] = sp
            elif prev["_lo_b"] < lo_r and lo_r >= ps + 0.10:
                # Cross-MC boundary: never pull MC_k before its win_start (song end)
                prev["abs_end"] = round(min(pe, lo_r), 3)
                r["abs_start"] = round(max(lo_r, prev["abs_end"]), 3)
                r["abs_end"] = round(min(r["_hi_b"], max(r["abs_start"] + min_d, ce)), 3)
            else:
                r["abs_start"] = pe
                r["abs_end"] = round(min(r["_hi_b"], max(pe + min_d, ce)), 3)

    # Enforce >=0.45s wherever room permits WITHOUT crossing per-MC [win_start, win_end]
    for i, r in enumerate(active_all):
        lo_b = r["_lo_b"]
        hi_b = r["_hi_b"]
        nxt = min(hi_b, active_all[i + 1]["abs_start"]) if i + 1 < N else hi_b
        prv = max(lo_b, active_all[i - 1]["abs_end"]) if i > 0 else lo_b
        if r["abs_end"] - r["abs_start"] < min_d:
            need = min_d - (r["abs_end"] - r["abs_start"])
            ext_r = min(need, max(0.0, nxt - r["abs_end"]))
            r["abs_end"] = round(r["abs_end"] + ext_r, 3)
            rem = min_d - (r["abs_end"] - r["abs_start"])
            if rem > 0.001:
                ext_l = min(rem, max(0.0, r["abs_start"] - prv))
                r["abs_start"] = round(r["abs_start"] - ext_l, 3)

    # P0-Critical #3 fix: Integer-millisecond validation & backward redistribution over [j..N)
    # when overlapping finale cues pack against MASTER_MAX_CS (handles j == 0 cleanly!)
    min_slot_ms = max(1, min(int(round(min_d * 1000.0)), max_ms // max(1, N)))
    spans_ms: list[list[int]] = []
    for r in active_all:
        s_ms = max(0, min(max_ms, int(round(r["abs_start"] * 1000.0))))
        e_ms = max(0, min(max_ms, int(round(r["abs_end"] * 1000.0))))
        spans_ms.append([s_ms, e_ms])

    # Repair index 0 if degenerate
    if spans_ms[0][1] <= spans_ms[0][0]:
        if spans_ms[0][0] >= max_ms:
            spans_ms[0][0] = max(0, max_ms - min_slot_ms)
        spans_ms[0][1] = min(max_ms, spans_ms[0][0] + min_slot_ms)

    # Forward monotonic clamp
    for i in range(1, N):
        if spans_ms[i][0] < spans_ms[i - 1][1]:
            spans_ms[i][0] = spans_ms[i - 1][1]
        if spans_ms[i][1] <= spans_ms[i][0]:
            spans_ms[i][1] = min(max_ms, spans_ms[i][0] + min_slot_ms)

    # Backward redistribution over [j..N) if any cue overflowed/collapsed at MASTER_MAX_CS
    needs_backshift = any(s >= e or e > max_ms for s, e in spans_ms) or any(
        spans_ms[i][0] < spans_ms[i - 1][1] for i in range(1, N)
    )
    if needs_backshift:
        j = N - 1
        while j > 0 and (
            spans_ms[j][0] + (N - j) * min_slot_ms > max_ms
            or spans_ms[j][1] <= spans_ms[j][0]
            or spans_ms[j][0] < spans_ms[j - 1][1]
        ):
            j -= 1
        while j > 0 and spans_ms[j - 1][1] + (N - j) * min_slot_ms > max_ms:
            j -= 1
        t0_ms = min(spans_ms[j][0], max(0, max_ms - (N - j) * min_slot_ms))
        if j > 0:
            t0_ms = max(t0_ms, spans_ms[j - 1][1])
        # Respect group's win_start floor if room permits
        win_floor_ms = int(round(active_all[j]["_lo_b"] * 1000.0))
        if win_floor_ms + (N - j) <= max_ms:
            t0_ms = max(t0_ms, win_floor_ms)
        count = N - j
        avail_ms = max(count, max_ms - t0_ms)
        for off_i in range(count):
            idx = j + off_i
            s_i = t0_ms + (avail_ms * off_i) // count
            e_i = t0_ms + (avail_ms * (off_i + 1)) // count
            if e_i <= s_i:
                e_i = s_i + 1
            spans_ms[idx] = [s_i, e_i]

    for i, r in enumerate(active_all):
        r["abs_start"] = spans_ms[i][0] / 1000.0
        r["abs_end"] = spans_ms[i][1] / 1000.0
        assert r["abs_end"] > r["abs_start"], f"Invalid MC span: {r}"
        if i > 0:
            assert r["abs_start"] >= active_all[i - 1]["abs_end"], f"Overlap MC span: {active_all[i - 1]} vs {r}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Align & RMS-tighten Encore/Interlude MC segments (pure local).")
    parser.add_argument("--proj-dir", type=Path, required=True, help="Concert project directory on D: drive.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional explicit path to manifest.json.")
    parser.add_argument("--mc-asr-dir", type=Path, default=None, help="Optional explicit directory for *_whisper_mc.json.")
    parser.add_argument("--input", type=Path, default=None, help="Optional override path to translations/mc_bilingual.json.")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if strict_pass is False or 0 active cues.")
    args = parser.parse_args()

    configure_mc_project(args.proj_dir, manifest_path=args.manifest, mc_asr_dir=args.mc_asr_dir)

    t0 = time.perf_counter()
    manifest, _ = load_manifest(BASE_DIR, explicit=EXPLICIT_MANIFEST)
    ch_map: dict[str, dict[str, Any]] = {}
    for c in manifest.get("chapters") or []:
        raw_cid = str(c.get("chapter_id") or c.get("id") or "").strip()
        if raw_cid:
            ch_map[raw_cid] = c
            norm_cid = normalize_chapter_id(raw_cid)
            if norm_cid:
                ch_map[norm_cid] = c

    mc_metas = manifest.get("mc_segments") or [
        c for c in (manifest.get("chapters") or []) if str(c.get("type", "")).lower() == "mc"
    ]
    mc_meta_by_id: dict[str, dict[str, Any]] = {}
    for m in mc_metas:
        for key in ("mc_id", "id", "label", "chapter_id"):
            val = str(m.get(key) or "").strip()
            if val:
                mc_meta_by_id[val] = m
                mc_meta_by_id[val.upper()] = m
                mc_meta_by_id[val.lower()] = m
                norm_v = normalize_chapter_id(val)
                if norm_v:
                    mc_meta_by_id[norm_v] = m
        lbl = str(m.get("label") or "").strip()
        m_lbl = _MC_LABEL_PREFIX_RE.match(lbl)
        if m_lbl:
            tag = m_lbl.group(1)
            mc_meta_by_id[tag.upper()] = m
            mc_meta_by_id[tag.lower()] = m

    in_path = args.input or TRANS_PATH
    if not in_path.exists():
        print(f"[WAIT] {in_path} not ready yet.", flush=True)
        return 1

    raw_items = flatten_mc_bilingual(read_json(in_path))
    overrides = read_json(MC_OVERRIDES_PATH) if MC_OVERRIDES_PATH.exists() else {}
    orig_idx_counts = Counter(int(item.get("idx", pos)) for pos, item in enumerate(raw_items))
    has_idx_collision = any(cnt > 1 for cnt in orig_idx_counts.values())
    skip_keyed, skip_bare, span_keyed, span_bare = _parse_mc_overrides(overrides, has_idx_collision)

    # Normalize input rows
    rows: list[dict[str, Any]] = []
    for pos, item in enumerate(raw_items):
        idx = int(item.get("idx", pos))
        ch_id_raw = str(item.get("chapter_id") or item.get("chapter") or "").strip()
        mc_id = str(item.get("mc_id") or item.get("group") or "").strip()

        meta: dict[str, Any] = {}
        if mc_id:
            meta = mc_meta_by_id.get(mc_id) or mc_meta_by_id.get(mc_id.upper()) or {}
        if not mc_id and ch_id_raw:
            meta = mc_meta_by_id.get(ch_id_raw) or mc_meta_by_id.get(normalize_chapter_id(ch_id_raw)) or {}
            mc_id = str(meta.get("mc_id") or meta.get("id") or ch_id_raw).strip()
        if not mc_id:
            if len(mc_metas) == 1:
                meta = mc_metas[0]
                mc_id = str(meta.get("mc_id") or meta.get("id") or meta.get("chapter_id") or "").strip()
            if not mc_id:
                raise ValueError(
                    f"MC item at position {pos} (idx={idx}) is missing 'mc_id' and 'chapter_id' "
                    "(refusing to silently default to 'MC1')."
                )
        if not meta:
            meta = mc_meta_by_id.get(mc_id) or mc_meta_by_id.get(mc_id.upper()) or {}

        ch_id = ch_id_raw or str(meta.get("chapter_id") or meta.get("id") or "").strip()
        if ch_id and ch_id not in ch_map and normalize_chapter_id(ch_id) in ch_map:
            ch_id = normalize_chapter_id(ch_id)
        base_abs = meta_abs_start(meta, ch_map=ch_map) if meta else _ch_start_sec(ch_id, ch_map, 0.0)

        if "abs_start" in item and "abs_end" in item:
            a_s, a_e = float(item["abs_start"]), float(item["abs_end"])
        elif "abs_start_sec" in item and "abs_end_sec" in item:
            a_s, a_e = float(item["abs_start_sec"]), float(item["abs_end_sec"])
        elif "rel_start" in item and "rel_end" in item:
            a_s, a_e = base_abs + float(item["rel_start"]), base_abs + float(item["rel_end"])
        else:
            a_s, a_e = base_abs + float(item["start"]), base_abs + float(item["end"])

        ja_txt = str(item.get("ja", "")).strip()
        zh_txt = str(item.get("zh", "")).strip()
        is_empty = not ja_txt and not zh_txt
        bare_match_idx = pos if has_idx_collision else idx
        is_skip = bool(
            is_empty
            or item.get("skip")
            or item.get("live_omitted")
            or ((mc_id.upper(), idx) in skip_keyed)
            or (bare_match_idx in skip_bare)
        )
        if is_empty:
            method = "mc_empty_skipped"
        elif is_skip:
            method = "mc_skipped"
        else:
            method = "mc_rms_tightened"

        rows.append(
            {
                "pos": pos,
                "idx": idx,
                "mc_id": mc_id,
                "chapter_id": ch_id,
                "ja": ja_txt,
                "zh": zh_txt,
                "speaker": str(item.get("speaker") or "").strip(),
                "abs_start": round(max(0.0, min(a_s, max(0.0, MASTER_MAX_CS - 0.10))), 3),
                "abs_end": round(max(0.10, min(a_e, MASTER_MAX_CS)), 3),
                "skip": is_skip,
                "method": method,
            }
        )

    # Group by mc_id and tighten each against its corresponding RMS envelope
    by_mc: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_mc.setdefault(r["mc_id"], []).append(r)

    env_cache: dict[str, tuple[dict[str, Any] | None, float, str, str]] = {}
    for mc_id, grp_rows in by_mc.items():
        meta = mc_meta_by_id.get(mc_id) or mc_meta_by_id.get(mc_id.upper()) or {}
        wav_path, wav_abs_start = resolve_mc_audio(meta, ch_map)
        env = compute_rms_envelope(wav_path) if wav_path is not None else None
        if wav_path is not None:
            try:
                wav_label = str(wav_path.resolve().relative_to(BASE_DIR.resolve()))
            except ValueError:
                wav_label = str(wav_path)
        else:
            wav_label = "none"

        # Prevent MC cues from overlapping preceding song if sharing a chapter
        ch_id = str(meta.get("chapter_id") or grp_rows[0]["chapter_id"]).strip()
        norm_ch = normalize_chapter_id(ch_id) or ch_id
        ch_meta = ch_map.get(ch_id) or ch_map.get(norm_ch) or {}
        win_start = meta_abs_start(meta, ch_map=ch_map) if meta else meta_abs_start(ch_meta, ch_map=ch_map)

        song_aligned_path = BASE_DIR / "align" / f"{norm_ch}_aligned.json"
        if not song_aligned_path.exists() and ch_id and ch_id != norm_ch:
            song_aligned_path = BASE_DIR / "align" / f"{ch_id}_aligned.json"
        if song_aligned_path.exists():
            sa = read_json(song_aligned_path)
            song_ends: list[float] = []
            for x in sa.get("lines") or []:
                if not x.get("live_omitted") and x.get("abs_end") is not None:
                    song_ends.append(float(x["abs_end"]))
                sp = x.get("live_split_second_part")
                if isinstance(sp, dict) and sp.get("second_abs_end") is not None:
                    song_ends.append(float(sp["second_abs_end"]))
            for ex in sa.get("live_extra_lines") or []:
                if ex.get("abs_end") is not None:
                    song_ends.append(float(ex["abs_end"]))
            if song_ends:
                win_start = max(win_start, max(song_ends) + 0.05)

        raw_win_end = None
        for ek in ("abs_end_sec", "abs_end", "end_sec", "end"):
            if meta.get(ek) is not None:
                raw_win_end = float(meta[ek])
                break
        if raw_win_end is None:
            if ch_meta.get("end_sec") is not None:
                raw_win_end = float(ch_meta["end_sec"])
            else:
                dur_m = meta_duration(meta) or meta_duration(ch_meta)
                raw_win_end = (win_start + dur_m) if dur_m > 0 else MASTER_MAX_CS
        win_end = min(MASTER_MAX_CS, raw_win_end)

        for r in grp_rows:
            r["_win_start"] = win_start
            r["_win_end"] = win_end

        words_abs, asr_path = load_mc_whisper_words(meta, ch_map)
        asr_label = "none"
        if asr_path is not None:
            try:
                asr_label = str(asr_path.resolve().relative_to(BASE_DIR.resolve()))
            except ValueError:
                asr_label = str(asr_path)
        env_cache[mc_id] = (env, wav_abs_start, wav_label, asr_label)

        tighten_group(grp_rows, env, wav_abs_start, win_start, win_end, words_abs)

    # Apply manual overrides keyed by (mc_id, orig_idx) or unambiguous global index
    for r in rows:
        bare_match_idx = r["pos"] if has_idx_collision else r["idx"]
        ov = span_keyed.get((r["mc_id"].upper(), r["idx"]))
        if ov is None:
            ov = span_bare.get(bare_match_idx)
        if ov is not None:
            lo_b = 0.0 if ov.get("allow_outside_window") else float(r.get("_win_start", 0.0))
            hi_b = MASTER_MAX_CS if ov.get("allow_outside_window") else min(MASTER_MAX_CS, float(r.get("_win_end", MASTER_MAX_CS)))
            if hi_b <= lo_b + 0.10:
                hi_b = MASTER_MAX_CS
            r["abs_start"] = round(max(lo_b, min(max(lo_b, hi_b - 0.10), float(ov["abs_start"]))), 3)
            r["abs_end"] = round(max(r["abs_start"] + 0.10, min(hi_b, float(ov["abs_end"]))), 3)
            r["method"] = str(ov.get("method", "mc_rms_manual"))
            if ov.get("allow_outside_window"):
                r["_win_start"] = min(float(r.get("_win_start", 0.0)), r["abs_start"])
                r["_win_end"] = max(float(r.get("_win_end", MASTER_MAX_CS)), r["abs_end"])

    # Global zero-overlap + >=0.45s min duration + per-MC [win_start, win_end] + strict MASTER_MAX_CS back-shift
    active_all = [r for r in rows if not r["skip"]]
    active_all.sort(key=lambda r: (r["abs_start"], r["abs_end"], r["pos"]))
    _enforce_global_mc_bounds(active_all, min_d=0.45)

    # Final output assembly & self-audit
    out_segs: list[dict[str, Any]] = []
    silent_cues = []
    lead_over_2s = []
    trail_over_2s = []
    igap_over_2s = []
    overlaps = []
    oob = []
    short_cues = []

    rows_sorted = sorted(rows, key=lambda r: (r["abs_start"], r["abs_end"], r["pos"]))
    prev_e = -1.0
    for new_idx, r in enumerate(rows_sorted):
        ch_id = r["chapter_id"]
        ch_start = _ch_start_sec(ch_id, ch_map, 0.0)
        a_s, a_e = float(r["abs_start"]), float(r["abs_end"])
        entry: dict[str, Any] = {
            "idx": new_idx,
            "orig_idx": r["idx"],
            "mc_id": r["mc_id"],
            "chapter_id": ch_id,
            "speaker": r["speaker"],
            "ja": r["ja"],
            "zh": r["zh"],
            "rel_start": round(a_s - ch_start, 3),
            "rel_end": round(a_e - ch_start, 3),
            "abs_start": round(a_s, 3),
            "abs_end": round(a_e, 3),
            "method": r["method"],
        }
        if r["skip"]:
            entry["skip"] = True
            out_segs.append(entry)
            continue

        if a_s < -0.001 or a_e > MASTER_MAX_CS + 0.001 or a_e <= a_s:
            oob.append({"idx": new_idx, "mc_id": r["mc_id"], "abs": [a_s, a_e], "reason": "master_oob"})
        if prev_e >= 0 and a_s < prev_e - 0.001:
            overlaps.append({"idx": new_idx, "mc_id": r["mc_id"], "prev_end": prev_e, "start": a_s})
        prev_e = a_e
        dur = round(a_e - a_s, 3)
        if dur < 0.45:
            short_cues.append({"idx": new_idx, "mc_id": r["mc_id"], "dur": dur, "ja": r["ja"]})

        env, wav_abs_start, _, _ = env_cache.get(r["mc_id"], (None, 0.0, "none", "none"))
        if env is not None:
            m = slice_metrics(env, a_s - wav_abs_start, a_e - wav_abs_start, db_thresh=-42.0)
            if m["wav_oob"]:
                oob.append(
                    {
                        "idx": new_idx,
                        "mc_id": r["mc_id"],
                        "abs": [a_s, a_e],
                        "reason": "wav_oob",
                        "wav_rel": [round(a_s - wav_abs_start, 2), round(a_e - wav_abs_start, 2)],
                        "wav_dur": round(env["duration"], 2),
                    }
                )
            if m["sil45"] > 0.60 or m["p90_db"] < -42.0:
                silent_cues.append({"idx": new_idx, "mc_id": r["mc_id"], "abs": [a_s, a_e], "ja": r["ja"], "rms": m})
            if m["lead"] > 2.0:
                lead_over_2s.append({"idx": new_idx, "mc_id": r["mc_id"], "lead": m["lead"], "ja": r["ja"]})
            if m["trail"] > 2.0:
                trail_over_2s.append({"idx": new_idx, "mc_id": r["mc_id"], "trail": m["trail"], "ja": r["ja"]})
            if m["igap"] > 2.0:
                igap_over_2s.append({"idx": new_idx, "mc_id": r["mc_id"], "igap": m["igap"], "ja": r["ja"]})

        out_segs.append(entry)

    # Per-MC group summary
    mc_groups = []
    for mc_id in sorted(by_mc.keys()):
        g_segs = [x for x in out_segs if x["mc_id"] == mc_id and not x.get("skip")]
        _, _, wav_label, asr_label = env_cache.get(mc_id, (None, 0.0, "none", "none"))
        mc_groups.append(
            {
                "mc_id": mc_id,
                "chapter_id": g_segs[0]["chapter_id"] if g_segs else "",
                "wav_source": wav_label,
                "asr_source": asr_label,
                "active_cues": len(g_segs),
                "abs_start": g_segs[0]["abs_start"] if g_segs else None,
                "abs_end": g_segs[-1]["abs_end"] if g_segs else None,
            }
        )

    strict_pass = (
        len(silent_cues) == 0
        and len(lead_over_2s) == 0
        and len(trail_over_2s) == 0
        and len(igap_over_2s) == 0
        and len(overlaps) == 0
        and len(oob) == 0
        and len(short_cues) == 0
    )

    payload = {
        "concert": CONCERT_TITLE,
        "master_duration_sec": MASTER_DURATION_SEC,
        "master_max_cs": MASTER_MAX_CS,
        "total_cues": len(out_segs),
        "active_cues": sum(1 for x in out_segs if not x.get("skip")),
        "mc_groups": mc_groups,
        "segments": out_segs,
    }
    atomic_write_json(OUT_PATH, payload)

    report = {
        "concert": CONCERT_TITLE,
        "wall_sec": round(time.perf_counter() - t0, 2),
        "strict_pass": strict_pass,
        "total_cues": payload["total_cues"],
        "active_cues": payload["active_cues"],
        "mc_groups": mc_groups,
        "silent_cues": silent_cues,
        "lead_over_2s": lead_over_2s,
        "trail_over_2s": trail_over_2s,
        "igap_over_2s": igap_over_2s,
        "overlaps": overlaps,
        "oob": oob,
        "short_cues": short_cues,
    }
    atomic_write_json(REPORT_PATH, report)
    print(
        f"[{'PASS' if strict_pass else 'AUDIT_WARN'}] MC aligned: {payload['active_cues']} active cues across {len(mc_groups)} MCs | "
        f"sil={len(silent_cues)}, L/T/G={len(lead_over_2s)}/{len(trail_over_2s)}/{len(igap_over_2s)}, "
        f"ov={len(overlaps)}, oob={len(oob)}, short={len(short_cues)}",
        flush=True,
    )

    if args.strict and (not strict_pass or payload["active_cues"] == 0):
        print("[STRICT_FAIL] MC alignment failed strict audit or produced 0 active cues.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
