#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Fast 200x-RT MC Diarization, Voiceprint Classification & Selective Contact Sheet Builder.

Uses `<TOOL_ROOT>\bin\speech\speech.exe` +
`Nemotron-3-Diarization-99M-Q8_0.gguf` (offline 30.4s streaming mode, ~200x RT on 780M Vulkan0,
auto-fallback to CPU 8T) together with optional closed-set VA voiceprint identification
(`voiceprint_manager.py`, 3D-Speaker ERes2NetV2 / CAM++ ONNX):

  - Voiceprint mode (`--band <band>` with enrolled lineup VAs):
      1. Runs Nemotron-3-Diarization to detect multi-speaker overlap intervals (>=2 active speakers)
         and as fallback segmenter when no ASR JSON is present.
      2. Classifies ASR utterances (`<mc_id>_whisper_mc.json`) via `ClosedSetClassifier`, marks
         overlaps (`>=0.25s`), and writes `<mc_id>_speakers.json` with strict auto-accept gating.
      3. Renders 3x5 Selective Contact Sheet JPGs ONLY for `auto_accepted == False` cues (unless
         `--all-frames` is passed) with CJK-capable Pillow labels for fast human verification.
  - Pure-Nemotron fallback mode (no `--band`, `--no-voiceprint`, or cold-start unenrolled band):
      Preserves turn-change + `--max-interval` (default 22s) safety Contact Sheet extraction.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from lcs_common import (  # noqa: E402
    TOOL_ROOT,
    atomic_write_json,
    load_manifest,
    meta_abs_start_opt,
    normalize_chapter_id,
    run_subprocess_utf8,
    setup_d_drive_env,
)

SPEECH_EXE = TOOL_ROOT / "bin" / "speech" / "speech.exe"
DIAR_GGUF = TOOL_ROOT / "models" / "gguf" / "Nemotron-3-Diarization-99M-Q8_0.gguf"


def fmt_hms(sec: float) -> str:
    tenths = max(0, int(round(float(sec) * 10.0)))
    s_tot, t = divmod(tenths, 10)
    m_tot, s = divmod(s_tot, 60)
    h, m = divmod(m_tot, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{t}"


def fmt_ms(sec: float) -> str:
    tenths = max(0, int(round(float(sec) * 10.0)))
    s_tot, t = divmod(tenths, 10)
    m_tot, s = divmod(s_tot, 60)
    h, m = divmod(m_tot, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}.{t}"
    return f"{m:02d}:{s:02d}.{t}"


def detect_overlap_spans(diar_segs: list[dict[str, Any]]) -> list[tuple[float, float]]:
    """Return sorted merged (start, end) intervals where >=2 distinct Nemotron speakers overlap."""
    events: list[tuple[float, int, int]] = []
    for s in diar_segs:
        st, en, spk = float(s["start"]), float(s["end"]), int(s["speaker"])
        if en > st:
            events.append((st, 1, spk))
            events.append((en, -1, spk))
    events.sort(key=lambda x: (x[0], x[1]))

    active: dict[int, int] = {}
    spans: list[tuple[float, float]] = []
    prev_t: float | None = None
    for t, delta, spk in events:
        if prev_t is not None and t > prev_t and len(active) >= 2:
            if spans and prev_t <= spans[-1][1] + 1e-6:
                spans[-1] = (spans[-1][0], round(t, 3))
            else:
                spans.append((round(prev_t, 3), round(t, 3)))
        if delta > 0:
            active[spk] = active.get(spk, 0) + 1
        else:
            cnt = active.get(spk, 0) - 1
            if cnt <= 0:
                active.pop(spk, None)
            else:
                active[spk] = cnt
        prev_t = t
    return spans


def overlap_duration(start: float, end: float, spans: list[tuple[float, float]]) -> float:
    tot = 0.0
    for s0, s1 in spans:
        if s1 <= start:
            continue
        if s0 >= end:
            break
        tot += max(0.0, min(end, s1) - max(start, s0))
    return tot


def init_voiceprint_context(
    band: str | None,
    lineup: str | None,
    vp_model: str = "eres2netv2",
    threads: int = 4,
    no_voiceprint: bool = False,
) -> dict[str, Any] | None:
    """Load voiceprint_manager roster + enrolled VA voiceprints, or return None for cold-start fallback."""
    if not band or no_voiceprint:
        return None
    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    try:
        import voiceprint_manager as vp
    except Exception as exc:
        print(f"[diar-cs] WARN: voiceprint_manager import failed ({exc}); falling back to pure-Nemotron mode.", flush=True)
        return None

    try:
        cfg = vp.load_bands_config()
        bkey, preset, roster = vp.resolve_roster(cfg, band, lineup)
    except Exception as exc:
        print(f"[diar-cs] Voiceprint roster unavailable ({exc}); falling back to pure-Nemotron mode.", flush=True)
        return None

    missing = [m["va_id"] for m in roster if not vp.va_npz_path(vp.DEFAULT_VA_DIR, m["va_id"]).exists()]
    if missing:
        print(
            f"[diar-cs] Voiceprint cold-start for {bkey}/{preset}: "
            f"{len(missing)}/{len(roster)} VA(s) not enrolled ({', '.join(missing)}); "
            f"falling back to pure-Nemotron mode.",
            flush=True,
        )
        return None

    try:
        model_path = vp.resolve_model_path(vp_model)
        expected_model_id = model_path.stem
        va_store: dict[str, dict[str, Any]] = {}
        for m in roster:
            rec = vp.load_va_voiceprint(vp.DEFAULT_VA_DIR, m["va_id"])
            if rec["model_id"] != expected_model_id:
                print(
                    f"[diar-cs] Voiceprint model mismatch for {m['va_id']} "
                    f"(stored '{rec['model_id']}' != requested '{expected_model_id}'); "
                    f"falling back to pure-Nemotron mode.",
                    flush=True,
                )
                return None
            va_store[m["va_id"]] = rec
        embedder = vp.SpeakerEmbedder(model_path, threads=min(max(1, int(threads)), 4))
        clf = vp.ClosedSetClassifier(roster, va_store, method="lse")
    except Exception as exc:
        print(f"[diar-cs] WARN: Voiceprint init failed ({exc}); falling back to pure-Nemotron mode.", flush=True)
        return None

    print(
        f"[diar-cs] Voiceprint active: {bkey}/{preset} ({len(roster)} VAs, model={embedder.model_id}, T={clf.temperature:.4f})",
        flush=True,
    )
    return {
        "vp": vp,
        "band": bkey,
        "lineup": preset,
        "roster": roster,
        "embedder": embedder,
        "clf": clf,
    }


def _stem_matches_id(file_stem: str, target_id: str) -> bool:
    """Exact stem boundary match so e.g. 'ch1' never matches 'ch10'."""
    if not target_id:
        return False
    fs = file_stem.lower()
    tid = target_id.lower()
    return fs == tid or fs.startswith(f"{tid}_") or fs.startswith(f"{tid}-")


def resolve_asr_json(
    asr_arg: Path | None,
    proj_dir: Path | None,
    mc_id: str,
    chapter_id: str,
    num_jobs: int,
) -> Path | None:
    stems = list(
        dict.fromkeys(
            s
            for s in (
                mc_id,
                chapter_id,
                normalize_chapter_id(mc_id),
                normalize_chapter_id(chapter_id),
            )
            if s
        )
    )
    if asr_arg is not None:
        p = Path(asr_arg)
        if p.is_dir():
            for suffix in ("_whisper_mc.json", "_asr.json", ".json"):
                for stem in stems:
                    cand = p / f"{stem}{suffix}"
                    if cand.is_file():
                        return cand.resolve()
            return None
        if p.is_file() and num_jobs == 1:
            return p.resolve()
        if p.is_file() and any(_stem_matches_id(p.stem, s) for s in stems):
            return p.resolve()
        return None
    if proj_dir is not None:
        for base in (proj_dir / "mc_asr", proj_dir / "audio" / "mc_asr"):
            for suffix in ("_whisper_mc.json", "_asr.json"):
                for stem in stems:
                    cand = base / f"{stem}{suffix}"
                    if cand.is_file():
                        return cand.resolve()
    return None


def classify_utterances(
    vp_ctx: dict[str, Any],
    wav_path: Path,
    raw_segs: list[dict[str, Any]],
    overlap_spans: list[tuple[float, float]],
    min_prob: float = 0.85,
    min_margin: float = 0.30,
    min_dur: float = 1.0,
    overlap_min_sec: float = 0.25,
) -> tuple[list[dict[str, Any]], float]:
    """Classify utterance segments with ClosedSetClassifier and apply overlap + confidence gating."""
    import numpy as np

    vp = vp_ctx["vp"]
    embedder = vp_ctx["embedder"]
    clf = vp_ctx["clf"]
    char_by_va = {m["va_id"]: m["character_zh"] for m in vp_ctx["roster"]}

    wav = vp.load_audio_mono_16k(wav_path)
    t0 = time.perf_counter()
    embs, durs, emb_indices = [], [], []
    for i, s in enumerate(raw_segs):
        clip = vp.slice_wav(wav, float(s["start"]), float(s["end"]))
        if len(clip) < 1600:
            continue
        emb = embedder.embed_waveform(clip, sr=16000)
        if not np.all(np.isfinite(emb)):
            continue
        embs.append(emb)
        durs.append(len(clip) / 16000.0)
        emb_indices.append(i)

    preds = (
        clf.predict(
            np.stack(embs, axis=0),
            np.array(durs, dtype=np.float32),
            gate_top1=min_prob,
            gate_margin=min_margin,
            min_dur=min_dur,
        )
        if embs
        else []
    )
    dt_vp = time.perf_counter() - t0
    pred_by_i = dict(zip(emb_indices, preds))

    utterances: list[dict[str, Any]] = []
    for i, s in enumerate(raw_segs):
        st = round(float(s["start"]), 3)
        en = round(float(s["end"]), 3)
        dur_s = round(max(0.0, en - st), 3)
        ov_sec = overlap_duration(st, en, overlap_spans)
        is_overlap = bool(ov_sec >= overlap_min_sec)
        p = pred_by_i.get(i)
        if p is not None and math.isfinite(p["top1_prob"]) and math.isfinite(p["margin"]):
            auto_accepted = bool((not is_overlap) and bool(p["auto_accept"]))
            utterances.append({
                "idx": int(s.get("idx", i)),
                "start": st,
                "end": en,
                "duration": dur_s,
                "text": str(s.get("text", "")),
                "speaker_va": p["speaker_va"],
                "speaker_id": p["speaker_id"],
                "va_name_zh": p["va_name_zh"],
                "character_zh": p["character_zh"],
                "top1_prob": p["top1_prob"],
                "top2_prob": p["top2_prob"],
                "margin": p["margin"],
                "second_va": p["second_va"],
                "second_character_zh": char_by_va.get(p["second_va"], ""),
                "overlap": is_overlap,
                "overlap_sec": round(ov_sec, 3),
                "auto_accepted": auto_accepted,
            })
        else:
            utterances.append({
                "idx": int(s.get("idx", i)),
                "start": st,
                "end": en,
                "duration": dur_s,
                "text": str(s.get("text", "")),
                "speaker_va": None,
                "speaker_id": None,
                "va_name_zh": "",
                "character_zh": "",
                "top1_prob": 0.0,
                "top2_prob": 0.0,
                "margin": 0.0,
                "second_va": None,
                "second_character_zh": "",
                "overlap": is_overlap,
                "overlap_sec": round(ov_sec, 3),
                "auto_accepted": False,
            })
    return utterances, dt_vp


def select_voiceprint_frames(
    utterances: list[dict[str, Any]],
    dur: float,
    min_gap_sec: float = 2.5,
    max_interval_sec: float = 22.0,
    all_frames: bool = False,
) -> list[dict[str, Any]]:
    """Select Contact Sheet frames from classified utterances (review-only unless all_frames=True).

    Sorts candidates chronologically by grab timestamp, never suppresses distinct
    ``review`` or ``overlap`` cues behind ``auto_accepted`` cues (tight ``<=0.5s``
    dedup applies only within identical ``(badge, speaker_va)``), and applies
    ``max_interval_sec`` periodic grabs to long unaccepted segments.
    """
    max_t = max(0.0, dur - 0.2)
    candidates: list[dict[str, Any]] = []

    for u in utterances:
        if not all_frames and u["auto_accepted"]:
            continue
        st, en = float(u["start"]), float(u["end"])
        char = u.get("character_zh") or u.get("speaker_va") or "???"
        raw_prob = float(u.get("top1_prob", 0.0))
        pct = int(round((raw_prob if math.isfinite(raw_prob) else 0.0) * 100.0))
        if u["overlap"]:
            base_tag = f"OVERLAP: {char}? {pct}%" if u.get("speaker_va") else "OVERLAP: ???"
            base_reason, badge = "overlap", "overlap"
        elif u["auto_accepted"]:
            base_tag = f"{char} {pct}%"
            base_reason, badge = "accepted", "accepted"
        else:
            base_tag = f"{char}? {pct}%" if u.get("speaker_va") else "???"
            base_reason, badge = "review", "review"

        def _make_cand(t_val: float, reason_val: str, tag_val: str) -> dict[str, Any]:
            t_clamped = round(min(max(0.0, t_val), max_t), 2)
            return {
                "rel_sec": t_clamped,
                "utt_idx": u["idx"],
                "speaker_va": u.get("speaker_va"),
                "character_zh": u.get("character_zh", ""),
                "top1_prob": u.get("top1_prob", 0.0),
                "margin": u.get("margin", 0.0),
                "overlap": u["overlap"],
                "auto_accepted": u["auto_accepted"],
                "reason": reason_val,
                "badge": badge,
                "label": f"{fmt_ms(t_clamped)} [{tag_val}]",
            }

        seg_dur = max(0.0, en - st)
        if (not u["auto_accepted"]) and max_interval_sec > 0.0 and seg_dur >= max_interval_sec:
            t_cur = min(st + min(2.0, 0.2 * seg_dur), max(0.0, en - 0.2), max_t)
            first = True
            while t_cur <= min(en - 0.1, max_t) + 1e-6:
                if first:
                    candidates.append(_make_cand(t_cur, base_reason, base_tag))
                    first = False
                else:
                    candidates.append(_make_cand(t_cur, "interval", f"{base_tag}*"))
                t_nxt = t_cur + max_interval_sec
                if t_nxt <= t_cur + 1.0:
                    break
                t_cur = t_nxt
        else:
            t_grab = 0.5 * (st + en)
            candidates.append(_make_cand(t_grab, base_reason, base_tag))

    prio = {"overlap": 0, "review": 1, "accepted": 2}
    candidates.sort(key=lambda c: (c["rel_sec"], prio.get(c["badge"], 2), c["utt_idx"]))

    tight_gap = min(0.5, max(0.0, float(min_gap_sec)))
    picks: list[dict[str, Any]] = []
    for cand in candidates:
        if cand["badge"] == "accepted":
            if picks and (cand["rel_sec"] - picks[-1]["rel_sec"]) < min_gap_sec:
                continue
        else:
            # Never suppress review/overlap behind accepted or a different speaker/badge;
            # only deduplicate near-simultaneous (<=0.5s) frames for the same (badge, speaker_va).
            dup = False
            for prev in reversed(picks):
                dt = cand["rel_sec"] - prev["rel_sec"]
                if dt > tight_gap:
                    break
                if prev["badge"] == cand["badge"] and prev.get("speaker_va") == cand.get("speaker_va"):
                    dup = True
                    break
            if dup:
                continue
        picks.append(cand)
    return picks


def _parse_diarize_json(stdout: str) -> dict[str, Any] | None:
    """Parse single-line or multi-line JSON object from speech.exe stdout."""
    s = (stdout or "").strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder()
    pos = 0
    while True:
        idx = s.find("{", pos)
        if idx < 0:
            return None
        try:
            obj, _ = dec.raw_decode(s, idx)
            if isinstance(obj, dict) and ("segments" in obj or len(obj) > 0):
                return obj
        except json.JSONDecodeError:
            pass
        pos = idx + 1


def run_nemotron_diarize(
    wav_path: Path,
    device: str = "Vulkan0",
    threads: int = 8,
    onset: float = 0.5,
    offset: float = 0.5,
    timeout_sec: float = 300.0,
) -> tuple[list[dict[str, Any]], float, str]:
    if not SPEECH_EXE.exists() or not DIAR_GGUF.exists():
        raise FileNotFoundError(f"Missing speech.exe or Nemotron GGUF under {TOOL_ROOT}")

    used_dev = device
    for attempt_dev in ([device, "CPU"] if device.upper() != "CPU" else ["CPU"]):
        t0 = time.perf_counter()
        cmd = [
            str(SPEECH_EXE), "diarize", str(DIAR_GGUF),
            "--device", attempt_dev,
            "--threads", str(threads),
            "--streaming-mode", "offline",
            "--onset", str(onset),
            "--offset", str(offset),
            "--format", "json",
            str(wav_path),
        ]
        try:
            proc = run_subprocess_utf8(cmd, capture_output=True, text=True, timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            dt = time.perf_counter() - t0
            if attempt_dev.upper() == "CPU":
                raise RuntimeError(f"speech diarize timed out after {timeout_sec:.0f}s on CPU for {wav_path.name}")
            print(f"[diar-cs] Vulkan timed out ({dt:.1f}s), falling back to CPU...", flush=True)
            continue
        dt = time.perf_counter() - t0
        if proc.returncode == 0:
            used_dev = attempt_dev
            obj = _parse_diarize_json(proc.stdout)
            if obj is None:
                if attempt_dev.upper() != "CPU":
                    print("[diar-cs] Vulkan exited 0 with empty/invalid JSON output, falling back to CPU...", flush=True)
                    continue
                return [], dt, used_dev
            segs = [
                {
                    "speaker": int(s["speaker"]),
                    "start": round(float(s["start"]), 3),
                    "end": round(float(s["end"]), 3),
                }
                for s in (obj.get("segments") or [])
            ]
            if not segs and attempt_dev.upper() != "CPU":
                print("[diar-cs] Vulkan returned 0 segments, retrying on CPU to verify...", flush=True)
                continue
            segs.sort(key=lambda x: (x["start"], x["end"]))
            return segs, dt, used_dev
        if attempt_dev.upper() == "CPU":
            raise RuntimeError(f"speech diarize failed (rc={proc.returncode}): {proc.stderr[:400]}")
        print(f"[diar-cs] Vulkan failed ({proc.stderr.strip()[:120]}), falling back to CPU...", flush=True)
    return [], 0.0, used_dev


def select_contact_sheet_frames(
    segs: list[dict[str, Any]],
    dur: float,
    min_seg_dur: float = 0.40,
    min_gap_sec: float = 3.0,
    grab_offset_sec: float = 0.35,
    max_interval_sec: float = 22.0,
) -> list[dict[str, Any]]:
    """Select keyframe timestamps at speaker turn changes + periodic safety frames in long stretches."""
    clean = [s for s in segs if (s["end"] - s["start"]) >= min_seg_dur]
    picks: list[dict[str, Any]] = []
    prev_spk: int | None = None
    max_t = max(0.0, dur - 0.2)

    for s in clean:
        spk = s["speaker"]
        st, en = s["start"], s["end"]
        t_grab = min(max(0.0, st + grab_offset_sec), max(0.0, en - 0.1), max_t)
        if prev_spk is None or spk != prev_spk:
            if not picks or (t_grab - picks[-1]["rel_sec"]) >= min_gap_sec:
                picks.append({"rel_sec": round(t_grab, 2), "speaker": spk, "reason": "turn"})
            else:
                deferred = min(max(t_grab, picks[-1]["rel_sec"] + min_gap_sec), max_t)
                if deferred <= (en - 0.1) and deferred > picks[-1]["rel_sec"]:
                    picks.append({"rel_sec": round(deferred, 2), "speaker": spk, "reason": "turn"})
            prev_spk = spk
        # Safety net: insert periodic frames inside long stretches (protects merged close-timbre VAs)
        if max_interval_sec > 0 and picks:
            while (en - picks[-1]["rel_sec"]) >= max_interval_sec:
                nxt = round(min(picks[-1]["rel_sec"] + max_interval_sec, en - 0.2, max_t), 2)
                if nxt <= picks[-1]["rel_sec"] + 1.0:
                    break
                picks.append({"rel_sec": nxt, "speaker": spk, "reason": "interval"})

    # Also ensure no silent/unvoiced stretch > max_interval_sec goes unchecked if MC is active
    if not picks and dur > 1.0:
        step = max_interval_sec if max_interval_sec > 0 else 22.0
        t = min(3.0, dur * 0.5)
        while t < dur - 0.5:
            picks.append({"rel_sec": round(t, 2), "speaker": -1, "reason": "fallback"})
            t += step
    return picks


def _fit_label_to_width(draw: Any, text: str, font: Any, max_width: int) -> str:
    """Truncate label text with ellipsis so it fits strictly within max_width pixels."""
    if max_width <= 24 or not text:
        return text
    bx0, _, bx1, _ = draw.textbbox((0, 0), text, font=font)
    if (bx1 - bx0) <= max_width:
        return text
    ell = "..."
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        cand = text[:mid] + ell
        c0, _, c1, _ = draw.textbbox((0, 0), cand, font=font)
        if (c1 - c0) <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return (text[:lo] + ell) if lo > 0 else ell


def _load_cjk_font(size: int = 16) -> Any:
    from PIL import ImageFont

    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    candidates = [
        win_fonts / "msyhbd.ttc",
        win_fonts / "msyh.ttc",
        win_fonts / "simhei.ttf",
        win_fonts / "consolab.ttf",
        win_fonts / "arialbd.ttf",
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]
    for fp in candidates:
        if fp.is_file():
            try:
                return ImageFont.truetype(str(fp), size)
            except Exception:
                pass
    print("[diar-cs] WARN: No TrueType/CJK system font found; falling back to Pillow default font.", file=sys.stderr)
    return ImageFont.load_default()


def render_contact_sheets(
    mkv_path: Path,
    abs_start_sec: float,
    picks: list[dict[str, Any]],
    out_dir: Path,
    tmp_dir: Path,
    prefix: str,
    cols: int = 3,
    rows: int = 5,
    tile_w: int = 480,
    ffmpeg_timeout_sec: float = 30.0,
) -> list[Path]:
    """Fast input-seek each selected timestamp via FFmpeg, then label & tile into 3x5 JPG sheets via Pillow (zero Fontconfig dependency)."""
    import concurrent.futures
    from PIL import Image, ImageDraw

    if cols < 1 or rows < 1:
        raise ValueError(f"--cols and --rows must be >= 1 (got cols={cols}, rows={rows})")

    out_dir.mkdir(parents=True, exist_ok=True)
    for old_sheet in out_dir.glob(f"{prefix}_sheet_*.jpg"):
        try:
            old_sheet.unlink()
        except OSError:
            pass
    if not picks:
        return []

    frame_dir = tmp_dir / f"cs_frames_{prefix}"
    frame_dir.mkdir(parents=True, exist_ok=True)
    for old in frame_dir.glob("*.jpg"):
        try:
            old.unlink()
        except OSError:
            pass

    def _grab(idx_pk: tuple[int, dict[str, Any]]) -> tuple[int, Path | None, dict[str, Any], str]:
        idx, pk = idx_pk
        abs_t = abs_start_sec + float(pk["rel_sec"])
        dst = frame_dir / f"f_{idx:04d}.jpg"
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{abs_t:.3f}", "-i", str(mkv_path),
            "-frames:v", "1", "-vf", f"scale={tile_w}:-2", "-q:v", "3", str(dst),
        ]
        try:
            proc = run_subprocess_utf8(cmd, capture_output=True, text=True, timeout=ffmpeg_timeout_sec)
        except subprocess.TimeoutExpired:
            return idx, None, pk, f"ffmpeg frame grab timed out at abs_t={abs_t:.3f}s"
        if proc.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
            return idx, dst, pk, ""
        err = (proc.stderr or "").strip()[:200] or f"rc={proc.returncode}"
        return idx, None, pk, f"ffmpeg frame grab failed at abs_t={abs_t:.3f}s: {err}"

    sheets: list[Path] = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            grabbed = sorted(ex.map(_grab, enumerate(picks)), key=lambda x: x[0])

        errs = [err for _, fp, _, err in grabbed if fp is None and err]
        if errs:
            shown = "; ".join(errs[:3])
            extra = f" (+{len(errs) - 3} more)" if len(errs) > 3 else ""
            print(f"[diar-cs] WARN: {len(errs)}/{len(picks)} frame grab(s) failed for {prefix}: {shown}{extra}", file=sys.stderr)

        valid = [(idx, fp, pk) for idx, fp, pk, _ in grabbed if fp is not None]
        if not valid:
            return []

        font = _load_cjk_font(16)
        pad = 4
        per_sheet = cols * rows

        # Probe first readable frame inside try/finally so corrupt JPG never leaks temp files
        w0, h0 = 0, 0
        readable: list[tuple[int, Path, dict[str, Any]]] = []
        for idx, fp, pk in valid:
            try:
                with Image.open(fp) as probe_im:
                    probe_im.load()
                    if w0 == 0:
                        w0, h0 = probe_im.size
                readable.append((idx, fp, pk))
            except Exception as exc:
                print(f"[diar-cs] WARN: unreadable frame {fp.name}: {exc}", file=sys.stderr)
        if not readable or w0 <= 0 or h0 <= 0:
            return []

        max_label_w = max(40, w0 - 20)
        for s_idx in range(0, len(readable), per_sheet):
            batch = readable[s_idx : s_idx + per_sheet]
            sheet_no = s_idx // per_sheet + 1
            r_actual = max(1, math.ceil(len(batch) / cols))
            canvas = Image.new("RGB", (cols * w0 + (cols + 1) * pad, r_actual * h0 + (r_actual + 1) * pad), (24, 24, 24))
            draw = ImageDraw.Draw(canvas, "RGBA")
            for j, (orig_idx, fp, pk) in enumerate(batch):
                rr, cc = divmod(j, cols)
                x0 = pad + cc * (w0 + pad)
                y0 = pad + rr * (h0 + pad)
                with Image.open(fp) as im:
                    if im.size != (w0, h0):
                        im = im.resize((w0, h0))
                    canvas.paste(im.convert("RGB"), (x0, y0))
                if "label" in pk:
                    label = f"#{orig_idx + 1:02d} {pk['label']}"
                else:
                    rel_t = float(pk["rel_sec"])
                    abs_t = abs_start_sec + rel_t
                    spk = pk["speaker"]
                    spk_tag = f"SPK_{spk:02d}" if spk >= 0 else "SPK_??"
                    if pk["reason"] == "interval":
                        spk_tag += "*"
                    label = f"#{orig_idx + 1:02d} {fmt_hms(rel_t)} ({fmt_hms(abs_t)}) [{spk_tag}]"

                label = _fit_label_to_width(draw, label, font, max_label_w)
                badge = pk.get("badge")
                if badge == "overlap":
                    box_fill, txt_fill = (130, 24, 24, 215), (255, 225, 160, 255)
                elif badge == "accepted":
                    box_fill, txt_fill = (16, 75, 36, 205), (215, 255, 225, 255)
                else:
                    box_fill, txt_fill = (0, 0, 0, 200), (255, 255, 255, 255)

                bx0, by0, bx1, by1 = draw.textbbox((x0 + 9, y0 + 7), label, font=font)
                draw.rectangle(
                    [max(x0 + 2, bx0 - 5), max(y0 + 2, by0 - 3), min(x0 + w0 - 2, bx1 + 5), min(y0 + h0 - 2, by1 + 4)],
                    fill=box_fill,
                )
                draw.text((x0 + 9, y0 + 7), label, fill=txt_fill, font=font)
            out_jpg = out_dir / f"{prefix}_sheet_{sheet_no:02d}.jpg"
            canvas.save(out_jpg, format="JPEG", quality=88)
            sheets.append(out_jpg)
    finally:
        for leftover in frame_dir.glob("*.jpg"):
            try:
                leftover.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            frame_dir.rmdir()
        except OSError:
            pass
    return sheets


def main() -> int:
    ap = argparse.ArgumentParser(description="Nemotron-3-Diarization + Voiceprint Selective 3x5 Contact Sheet generator.")
    ap.add_argument("--mkv", type=Path, required=True, help="Source concert MKV/MP4 video path.")
    ap.add_argument("--proj-dir", type=Path, default=None, help="Concert project dir (reads manifest.json mc_segments).")
    ap.add_argument("--chapters", type=str, default=None, help="Comma-separated MC chapter IDs (e.g. ch04,ch23).")
    ap.add_argument("--wav", type=Path, default=None, help="Standalone 16kHz WAV (when not using --proj-dir).")
    ap.add_argument("--abs-start", type=float, default=0.0, help="Chapter absolute start sec in MKV (standalone mode).")
    ap.add_argument("--name", type=str, default="mc", help="Output prefix (standalone mode).")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to <proj-dir>/preview/mc_contact_sheets).")
    ap.add_argument("--band", type=str, default=None, help="Band key/alias for closed-set VA voiceprint identification.")
    ap.add_argument("--lineup", type=str, default=None, help="Optional lineup preset or comma-separated VA/speaker subset.")
    ap.add_argument("--asr-json", type=Path, default=None, help="ASR JSON file/dir (auto-discovers <proj-dir>/mc_asr/<mc_id>_whisper_mc.json).")
    ap.add_argument("--vp-model", choices=["eres2netv2", "campplus"], default="eres2netv2", help="Voiceprint ONNX model (default eres2netv2).")
    ap.add_argument("--min-prob", type=float, default=0.85, help="Voiceprint auto-accept min top-1 probability (default 0.85).")
    ap.add_argument("--min-margin", type=float, default=0.30, help="Voiceprint auto-accept min top1-top2 margin (default 0.30).")
    ap.add_argument("--min-dur", type=float, default=1.0, help="Voiceprint auto-accept min utterance duration in sec (default 1.0).")
    ap.add_argument("--all-frames", action="store_true", help="Force full Contact Sheet (render all utterances, not only review cues).")
    ap.add_argument("--no-voiceprint", action="store_true", help="Disable voiceprint classification and use pure-Nemotron mode.")
    ap.add_argument("--device", type=str, default="Vulkan0", help="speech.cpp device (default Vulkan0, auto-fallback CPU).")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--onset", type=float, default=0.5)
    ap.add_argument("--offset", type=float, default=0.5)
    ap.add_argument("--min-gap", type=float, default=None, help="Min seconds between frames (default 2.5 in voiceprint mode, 3.0 in Nemotron mode).")
    ap.add_argument("--max-interval", type=float, default=22.0, help="Safety frame interval during long single-ID stretches (default 22.0).")
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--rows", type=int, default=5)
    args = ap.parse_args()
    if args.cols < 1 or args.rows < 1:
        raise SystemExit(f"--cols and --rows must be >= 1 (got cols={args.cols}, rows={args.rows})")

    import soundfile as sf

    proj: Path | None = None
    jobs: list[dict[str, Any]] = []
    if args.proj_dir is not None:
        proj = args.proj_dir.resolve()
        manifest, _ = load_manifest(proj)
        ch_map: dict[str, dict[str, Any]] = {}
        for ch in manifest.get("chapters") or []:
            raw_cid = ch.get("chapter_id") or ch.get("id") or ch.get("chapter") or ""
            if raw_cid:
                ch_map[str(raw_cid)] = ch
                norm_cid = normalize_chapter_id(raw_cid)
                if norm_cid:
                    ch_map.setdefault(norm_cid, ch)
        wanted: set[str] | None = None
        if args.chapters:
            wanted = set()
            for tok in args.chapters.split(","):
                t = tok.strip()
                if t:
                    wanted.add(t)
                    nt = normalize_chapter_id(t)
                    if nt:
                        wanted.add(nt)
        out_dir = args.out_dir or (proj / "preview" / "mc_contact_sheets")
        tmp_dir = proj / "tmp"
        for m in manifest.get("mc_segments") or []:
            mid = m["mc_id"]
            cid = m.get("chapter_id", mid)
            ttype = str(m.get("track_type") or m.get("type") or "mc").lower()
            if wanted:
                m_keys = {mid, cid, normalize_chapter_id(mid), normalize_chapter_id(cid)}
                if not (m_keys & wanted):
                    continue
            elif ttype in ("narration", "curtain_call"):
                continue
            wav_rel = m.get("wav_16k_path") or f"audio/chapters_16k/{mid}.wav"
            wav_p = (proj / wav_rel) if not Path(wav_rel).is_absolute() else Path(wav_rel)
            if not wav_p.exists():
                alt = proj / "audio" / "mc_clips" / f"{mid}.wav"
                if alt.exists():
                    wav_p = alt
            if wav_p.exists():
                abs_opt = meta_abs_start_opt(m, ch_map=ch_map)
                if abs_opt is None:
                    print(
                        f"[diar-cs] WARN: {mid} lacks abs_start_sec/start_sec in manifest; defaulting abs_start=0.0",
                        file=sys.stderr,
                    )
                    abs_val = 0.0
                else:
                    abs_val = abs_opt
                jobs.append({"id": mid, "cid": cid, "wav": wav_p, "abs_start": abs_val})
    else:
        if args.wav is None:
            raise SystemExit("Provide either --proj-dir or --wav.")
        out_dir = args.out_dir or args.wav.parent / "mc_contact_sheets"
        tmp_dir = out_dir / "_tmp"
        jobs.append({"id": args.name, "cid": args.name, "wav": args.wav.resolve(), "abs_start": float(args.abs_start)})

    if not jobs:
        print("[diar-cs] No matching MC WAV files found.", flush=True)
        return 0

    tmp_dir.mkdir(parents=True, exist_ok=True)
    setup_d_drive_env(proj, extra={"TEMP": str(tmp_dir), "TMP": str(tmp_dir), "TMPDIR": str(tmp_dir)})

    vp_ctx = init_voiceprint_context(
        args.band,
        args.lineup,
        vp_model=args.vp_model,
        threads=args.threads,
        no_voiceprint=args.no_voiceprint,
    )

    for j in jobs:
        mid, cid, wav_p, abs0 = j["id"], j["cid"], j["wav"], j["abs_start"]
        try:
            dur = float(sf.info(str(wav_p)).duration)
        except Exception as exc:
            print(f"[diar-cs] WARN: skipping unreadable/corrupt WAV {wav_p} ({mid}): {exc}", file=sys.stderr)
            continue
        segs, dt, dev = run_nemotron_diarize(wav_p, device=args.device, threads=args.threads, onset=args.onset, offset=args.offset)
        overlap_spans = detect_overlap_spans(segs)

        speakers_p: Path | None = None
        vp_summary: dict[str, Any] | None = None
        mode = "nemotron"
        picks: list[dict[str, Any]] = []

        if vp_ctx is not None:
            asr_p = resolve_asr_json(args.asr_json, proj, mid, cid, len(jobs))
            if asr_p is not None:
                raw_segs = vp_ctx["vp"].load_segments_json(asr_p)
                seg_src = str(asr_p)
            else:
                raw_segs = [
                    {
                        "idx": idx,
                        "start": s["start"],
                        "end": s["end"],
                        "duration": round(s["end"] - s["start"], 3),
                        "text": "",
                    }
                    for idx, s in enumerate(segs)
                    if (s["end"] - s["start"]) >= 0.25
                ]
                seg_src = "nemotron_fallback"
                print(
                    f"[diar-cs] {mid}: no ASR JSON found; classifying {len(raw_segs)} Nemotron segment(s) as fallback.",
                    flush=True,
                )

            if raw_segs:
                utterances, dt_vp = classify_utterances(
                    vp_ctx,
                    wav_p,
                    raw_segs,
                    overlap_spans,
                    min_prob=args.min_prob,
                    min_margin=args.min_margin,
                    min_dur=args.min_dur,
                )
                n_tot = len(utterances)
                n_acc = sum(1 for u in utterances if u["auto_accepted"])
                n_rev = n_tot - n_acc
                n_ov = sum(1 for u in utterances if u["overlap"])
                acc_pct = round(100.0 * n_acc / max(1, n_tot), 2)

                out_dir.mkdir(parents=True, exist_ok=True)
                speakers_p = out_dir / f"{mid}_speakers.json"
                speakers_payload = {
                    "mc_id": mid,
                    "band": vp_ctx["band"],
                    "lineup": vp_ctx["lineup"],
                    "active_vas": [m["va_id"] for m in vp_ctx["roster"]],
                    "model_id": vp_ctx["embedder"].model_id,
                    "calibrated_temperature": round(vp_ctx["clf"].temperature, 5),
                    "segments_source": seg_src,
                    "wav": str(wav_p),
                    "abs_start_sec": abs0,
                    "duration_sec": round(dur, 3),
                    "gate": {
                        "min_prob": args.min_prob,
                        "min_margin": args.min_margin,
                        "min_dur": args.min_dur,
                        "overlap_min_sec": 0.25,
                    },
                    "total_utterances": n_tot,
                    "auto_accepted_count": n_acc,
                    "review_count": n_rev,
                    "overlap_count": n_ov,
                    "auto_accept_pct": acc_pct,
                    "vp_infer_sec": round(dt_vp, 3),
                    "overlap_spans": [[s0, s1] for s0, s1 in overlap_spans],
                    "utterances": utterances,
                }
                atomic_write_json(speakers_p, speakers_payload)

                vp_gap = 2.5 if args.min_gap is None else args.min_gap
                picks = select_voiceprint_frames(
                    utterances, dur, min_gap_sec=vp_gap, max_interval_sec=args.max_interval, all_frames=args.all_frames
                )
                mode = "voiceprint_all" if args.all_frames else "voiceprint_selective"
                vp_summary = {
                    "band": vp_ctx["band"],
                    "lineup": vp_ctx["lineup"],
                    "model_id": vp_ctx["embedder"].model_id,
                    "total_utterances": n_tot,
                    "auto_accepted_count": n_acc,
                    "review_count": n_rev,
                    "overlap_count": n_ov,
                    "auto_accept_pct": acc_pct,
                    "vp_infer_sec": round(dt_vp, 3),
                }

        if mode == "nemotron":
            nem_gap = 3.0 if args.min_gap is None else args.min_gap
            picks = select_contact_sheet_frames(segs, dur, min_gap_sec=nem_gap, max_interval_sec=args.max_interval)

        sheets = render_contact_sheets(args.mkv, abs0, picks, out_dir, tmp_dir, mid, cols=args.cols, rows=args.rows)

        spks = sorted({s["speaker"] for s in segs})
        meta: dict[str, Any] = {
            "mc_id": mid,
            "mode": mode,
            "wav": str(wav_p),
            "abs_start_sec": abs0,
            "duration_sec": round(dur, 3),
            "device": dev,
            "diarize_sec": round(dt, 2),
            "rtfx": round(dur / max(1e-6, dt), 1),
            "detected_speaker_ids": spks,
            "overlap_spans": [[s0, s1] for s0, s1 in overlap_spans],
            "segments": segs,
            "selected_frames": picks,
            "contact_sheets": [str(s) for s in sheets],
        }
        if speakers_p is not None:
            meta["speakers_json"] = str(speakers_p)
        if vp_summary is not None:
            meta["voiceprint_summary"] = vp_summary

        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out_dir / f"{mid}_diarize.json", meta)
        if vp_summary is not None:
            print(
                f"[diar-cs] {mid} ({dur:.1f}s) [{mode}]: diarize={dt:.2f}s ({dur/max(1e-6,dt):.1f}x RT on {dev}), "
                f"vp={vp_summary['vp_infer_sec']:.2f}s, ov_spans={len(overlap_spans)} | "
                f"auto_accept={vp_summary['auto_accepted_count']}/{vp_summary['total_utterances']} "
                f"({vp_summary['auto_accept_pct']:.1f}%), review={vp_summary['review_count']} (ov={vp_summary['overlap_count']}) | "
                f"frames={len(picks)} -> {len(sheets)} sheet(s) in {out_dir}",
                flush=True,
            )
        else:
            print(
                f"[diar-cs] {mid} ({dur:.1f}s) [{mode}]: diarize={dt:.2f}s ({dur/max(1e-6,dt):.1f}x RT on {dev}), "
                f"spks={len(spks)}, frames={len(picks)} -> {len(sheets)} sheet(s) in {out_dir}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
