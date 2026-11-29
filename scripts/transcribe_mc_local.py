#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Pure-local MC / Narration / Relay / Curtain-Call Transcription + Rule #11 Gap Recovery.

Upgraded features:
  1. Auto-selects Haas-ja-v1.0 Q8_0 (speech.cpp Vulkan0/CPU 2-pass with batched CLI calls,
     Pass-2 glossary keyword reconciliation + synchronized word tokens, and slice-level
     Haas->Whisper hybrid fallback for loud-cheering/dropped speech slices) or Batched CPU
     INT8 faster-whisper (`BatchedInferencePipeline` + Silero VAD v6.3).
  2. 300-3400Hz vocal-band spectral ratio + flatness gate + p95-adaptive threshold on
     `find_vad_gaps()` so broadband audience applause is NOT re-transcribed while quiet
     masters and off-mic bows are preserved.
  3. Auto non-VAD energy-sliced mode for `narration`, `relay`, `curtain_call`, and `spoken`,
     and automatic separated vocals preference (`audio/vocals_16k/{mid}_vocals.wav`) when
     `noisy: true` is set in `manifest.json`.
  4. Padded quiet-valley chunking (`±1.0s` context, clipped to `[c0, c1]`) & multi-process
     parallelism (`--workers 2 --cpu-threads 4`) plus incremental merge in `finally`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import difflib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from lcs_common import (
    TOOL_ROOT,
    atomic_write_json,
    atomic_write_text,
    load_manifest,
    meta_abs_start_opt,
    normalize_chapter_id,
    read_json,
    run_subprocess_utf8,
    setup_d_drive_env,
)
from lib_phonetic import (
    HALLUCINATION_RE,
    is_hallucination as _lib_is_hallucination,
    is_repetitive_garbage as _lib_is_repetitive_garbage,
)
from lib_rms import (
    compute_rms_envelope,
    estimate_p95_db,
    load_mono_16k,
    split_spans_at_valleys,
)

SILERO_V63_ONNX = TOOL_ROOT / "models" / "vad" / "silero_vad_v6.3.onnx"
SPEECH_EXE = TOOL_ROOT / "bin" / "speech" / "speech.exe"
HAAS_GGUF = TOOL_ROOT / "models" / "gguf" / "Haas-616M-ja-v1.0-Q8_0.gguf"

# Hard spam/credits + anchored noise tags only; genuine MC speech mentioning "音楽"
# or curtain-call farewells ("本日はお疲れ様でした", confident "ありがとうございました")
# are NEVER deleted.
_MC_HARD_HALL_RE = re.compile(
    r"(?:"
    r"ご視聴|作詞・作曲|初音ミク|チャンネル登録|高評価|サブタイトル|字幕|ご覧いただき|"
    r"Thank you for watching|Thanks for watching|\bSubtitles by\b|(?<![A-Za-z])MBC(?![A-Za-z])|\bAmara\.org\b|"
    r"^\s*[\[\(（【]?\s*(?:拍手|音楽|効果音|歓声|無音|music|applause|laughter|silence)\s*[\]\)）】]?\s*$"
    r")",
    re.IGNORECASE,
)
# Exported alias pointing at the anchored lib_phonetic regex.
HALL_RE = HALLUCINATION_RE

SENT_END_RE = re.compile(r"[。！？!?…]+$")
SOFT_BREAK_RE = re.compile(r"[、,]+$")
BASE_TRAPS = [
    "レーザー", "表意", "憑依", "朝しましょう", "対話", "哀れて",
    "武道館", "有明", "We are", "タオル", "ライブショー",
]

MAX_HAAS_BATCH_FILES = 24
MAX_HAAS_ARGV_CHARS = 12000
MAX_HAAS_KEYWORDS_CHARS = 8000


def _is_mc_hallucination(
    text: str,
    avg_logprob: float | None = None,
    no_speech_prob: float | None = None,
) -> bool:
    """Anchored MC-safe hallucination check powered by ``lib_phonetic``."""
    t = (text or "").strip()
    if not t:
        return True
    if _MC_HARD_HALL_RE.search(t):
        return True
    if _lib_is_repetitive_garbage(t, avg_logprob=avg_logprob):
        return True
    # Soft standalone outro phrases (e.g. お疲れ様でした / ありがとうございました) are genuine
    # concert curtain-call dialogue unless Whisper explicitly signals low-confidence silence.
    if avg_logprob is not None and avg_logprob < -1.0 and (no_speech_prob is None or no_speech_prob >= 0.60):
        return _lib_is_hallucination(t, avg_logprob=avg_logprob, no_speech_prob=no_speech_prob)
    return False


class SileroV63VADModel:
    """Drop-in Silero VAD v6.3 ONNX adapter for faster-whisper.vad.get_vad_model().

    Preserves BatchedInferencePipeline's native collect_chunks() + restore_speech_timestamps()
    while upgrading the underlying weights from bundled v6.0 to official v6.3.
    """

    def __init__(self, path: str) -> None:
        import onnxruntime

        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.log_severity_level = 4
        self.session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"], sess_options=opts)

    def __call__(self, audio: Any, num_samples: int = 512, context_size_samples: int = 64):
        import numpy as np

        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim != 1:
            arr = arr.reshape(-1)
        rem = arr.shape[0] % num_samples
        if rem:
            arr = np.pad(arr, (0, num_samples - rem))
        n_chunks = arr.shape[0] // num_samples
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, context_size_samples), dtype=np.float32)
        sr_arr = np.array(16000, dtype=np.int64)
        out_probs = np.empty(n_chunks, dtype=np.float32)
        for i in range(n_chunks):
            chunk = arr[i * num_samples : (i + 1) * num_samples].reshape(1, num_samples)
            inp = np.concatenate((context, chunk), axis=1)
            prob, state = self.session.run(None, {"input": inp, "state": state, "sr": sr_arr})
            context = inp[:, -context_size_samples:]
            out_probs[i] = float(prob[0, 0])
        return out_probs


_ACTIVE_SILERO_V63 = None


def activate_silero_v63() -> bool:
    """Hook faster_whisper.vad.get_vad_model to official Silero VAD v6.3 ONNX when available."""
    global _ACTIVE_SILERO_V63
    if not SILERO_V63_ONNX.exists():
        return False
    import faster_whisper.vad as fw_vad

    if _ACTIVE_SILERO_V63 is None:
        _ACTIVE_SILERO_V63 = SileroV63VADModel(str(SILERO_V63_ONNX))
    fw_vad.get_vad_model = lambda: _ACTIVE_SILERO_V63
    return True


def _setup_mc_env(proj_dir: Path) -> None:
    tmp = proj_dir / "tmp" / "mc_asr"
    tmp.mkdir(parents=True, exist_ok=True)
    setup_d_drive_env(proj_dir, extra={"TEMP": str(tmp), "TMP": str(tmp), "TMPDIR": str(tmp)})


def build_trap_regex(glossary_path: Path | None) -> re.Pattern[str]:
    terms = set(BASE_TRAPS)
    if glossary_path and glossary_path.exists():
        g = read_json(glossary_path)
        if isinstance(g, dict):
            for trap in g.get("asr_homophone_traps_rule11", []):
                if not isinstance(trap, dict):
                    continue
                for ex in trap.get("wrong_asr_examples", []):
                    ex_s = str(ex).strip()
                    if len(ex_s) >= 2:
                        terms.add(ex_s)
            for m in g.get("members", []):
                if not isinstance(m, dict):
                    continue
                for k in ("cast_jp", "cast_kana", "character_stage", "character_stage_kana"):
                    val = str(m.get(k) or "").strip()
                    if len(val) >= 2:
                        terms.add(val)
    ordered = sorted(terms, key=len, reverse=True)
    return re.compile("(" + "|".join(re.escape(t) for t in ordered) + ")", re.IGNORECASE)


def _has_major_overlap(sg: dict[str, Any], existing: list[dict[str, Any]], ratio: float = 0.5) -> bool:
    ws, we = float(sg["start"]), float(sg["end"])
    dur_s = we - ws
    if dur_s <= 0.0:
        return True
    for o in existing:
        ov = min(we, float(o["end"])) - max(ws, float(o["start"]))
        if ov > ratio * dur_s:
            return True
    return False


def is_speech_like_gap(clip: Any, sr: int, min_vocal_ratio: float = 0.42, max_flatness: float = 0.48) -> bool:
    """Distinguish real human speech/shout-outs from broadband audience applause noise.

    Applause is spectrally flat with heavy >3.5kHz energy; human speech (even off-mic farewells)
    concentrates energy in 250-3400Hz formants with much lower spectral flatness.
    """
    import numpy as np

    if len(clip) < int(sr * 0.25):
        return False
    win = min(len(clip), int(sr * 0.5))
    hop = max(1, int(sr * 0.25))
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    m_tot = (freqs >= 80.0) & (freqs <= 7800.0)
    m_voc = (freqs >= 250.0) & (freqs <= 3400.0)
    m_flat = (freqs >= 300.0) & (freqs <= 7500.0)
    hann = np.hanning(win).astype(np.float32)

    for st in range(0, max(1, len(clip) - win + 1), hop):
        seg = clip[st : st + win]
        if len(seg) < win:
            break
        mag = np.abs(np.fft.rfft(seg * hann)) + 1e-9
        pwr = mag ** 2
        tot_p = float(np.sum(pwr[m_tot]))
        if tot_p < 1e-9:
            continue
        voc_ratio = float(np.sum(pwr[m_voc])) / tot_p
        m_sub = mag[m_flat]
        flatness = float(np.exp(np.mean(np.log(m_sub))) / max(1e-9, float(np.mean(m_sub))))
        if voc_ratio >= min_vocal_ratio and flatness <= max_flatness:
            return True
    return False


def find_vad_gaps(
    y: Any,
    sr: int,
    segs: list[dict[str, Any]],
    thresh_db: float | None = None,
    min_gap_sec: float = 2.5,
    filter_applause: bool = True,
) -> tuple[list[tuple[float, float]], int]:
    import numpy as np

    dur = len(y) / float(sr) if sr > 0 else 0.0
    times, rms_db = compute_rms_envelope(y, sr, hop_sec=0.05, win_sec=0.10)
    n = len(times)
    if n == 0:
        return [], 0

    if thresh_db is None:
        p95 = estimate_p95_db(rms_db)
        eff_thresh = float(min(-28.0, max(-38.0, p95 - 16.0)))
    else:
        eff_thresh = float(thresh_db)

    covered = np.zeros(n, dtype=bool)
    for s in segs:
        f0 = max(0, int((float(s["start"]) - 0.45) / 0.05))
        f1 = min(n, int((float(s["end"]) + 0.45) / 0.05) + 1)
        covered[f0:f1] = True

    active = (rms_db >= eff_thresh) & (~covered)
    idx = np.flatnonzero(active)
    if len(idx) == 0:
        return [], 0

    gaps: list[tuple[float, float]] = []
    a = b = int(idx[0])
    for k in idx[1:]:
        k = int(k)
        if k - b <= int(1.5 / 0.05):
            b = k
        else:
            t0, t1 = float(times[a]), float(times[b])
            if t1 - t0 >= min_gap_sec:
                gaps.append((max(0.0, t0 - 0.3), min(dur, t1 + 0.3)))
            a = b = k
    t0, t1 = float(times[a]), float(times[b])
    if t1 - t0 >= min_gap_sec:
        gaps.append((max(0.0, t0 - 0.3), min(dur, t1 + 0.3)))

    split_gaps = split_spans_at_valleys(gaps, rms_db, times, max_span=24.0, overlap=0.15, hop_sec=0.05)
    if not filter_applause:
        return split_gaps, 0

    kept: list[tuple[float, float]] = []
    skipped = 0
    for g0, g1 in split_gaps:
        clip = y[int(g0 * sr) : int(g1 * sr)]
        if is_speech_like_gap(clip, sr):
            kept.append((g0, g1))
        else:
            skipped += 1
    return kept, skipped


def find_energy_islands_non_vad(y: Any, sr: int) -> list[tuple[float, float]]:
    """Energy-active slicing for narration/relay/curtain_call (avoids Silero VAD dropping soft voice)."""
    import numpy as np

    dur = len(y) / float(sr) if sr > 0 else 0.0
    if dur <= 32.0:
        return [(0.0, dur)] if dur > 0.0 else []
    times, rms_db = compute_rms_envelope(y, sr, hop_sec=0.02, win_sec=0.04)
    if len(times) == 0:
        return [(0.0, dur)]
    p95 = estimate_p95_db(rms_db, quiet_floor_db=-60.0, fallback_db=-25.0)
    thresh = max(min(p95 - 18.0, -34.0), -44.0)
    idx = np.flatnonzero(rms_db >= thresh)
    if len(idx) == 0:
        return [(0.0, dur)]

    islands: list[tuple[float, float]] = []
    a = b = int(idx[0])
    bridge = int(1.4 / 0.02)
    for k in idx[1:]:
        k = int(k)
        if k - b <= bridge:
            b = k
        else:
            t0, t1 = float(times[a]), float(times[b])
            if t1 - t0 >= 0.45:
                islands.append((max(0.0, t0 - 0.35), min(dur, t1 + 0.35)))
            a = b = k
    t0, t1 = float(times[a]), float(times[b])
    if t1 - t0 >= 0.45:
        islands.append((max(0.0, t0 - 0.35), min(dur, t1 + 0.35)))
    if not islands:
        return [(0.0, dur)]
    return split_spans_at_valleys(islands, rms_db, times, max_span=24.0, overlap=0.15, hop_sec=0.02)


def split_long_mc_chunks(y: Any, sr: int, target_chunk_sec: float = 210.0) -> list[tuple[float, float]]:
    """Split long MC (>6 min) along quietest RMS valleys so chunks can run in parallel."""
    import numpy as np

    dur = len(y) / float(sr) if sr > 0 else 0.0
    n_chunks = max(2, int(round(dur / target_chunk_sec)))
    times, rms_db = compute_rms_envelope(y, sr, hop_sec=0.10, win_sec=0.40)
    cuts = [0.0]
    for i in range(1, n_chunks):
        ideal = dur * i / n_chunks
        lo, hi = max(cuts[-1] + 60.0, ideal - 30.0), min(dur - 45.0, ideal + 30.0)
        if lo >= hi:
            continue
        mask = (times >= lo) & (times <= hi)
        if np.any(mask):
            sub_idx = np.flatnonzero(mask)
            cut = float(times[sub_idx[int(np.argmin(rms_db[sub_idx]))]])
        else:
            cut = ideal
        cuts.append(cut)
    cuts.append(dur)
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def split_batched_segment_by_words(
    seg: dict[str, Any],
    pause_sec: float = 0.55,
    max_chars: int = 40,
    max_dur: float = 7.5,
) -> list[dict[str, Any]]:
    """Split a long chunk back into natural sentence-level MC cues with a hard char/dur cap."""
    words = seg.get("words") or []
    if len(words) <= 2 or (seg["end"] - seg["start"] <= max_dur and len(seg["text"]) <= max_chars):
        return [seg]

    hard_chars = max(max_chars + 10, int(round(max_chars * 1.5)))
    hard_dur = max(max_dur + 2.5, max_dur * 1.5)

    out: list[dict[str, Any]] = []
    buf: list[dict[str, Any]] = []

    def flush() -> None:
        if not buf:
            return
        txt = "".join(w["word"] for w in buf).strip()
        if not txt:
            buf.clear()
            return
        out.append({
            "id": -1,
            "start": buf[0]["start"],
            "end": buf[-1]["end"],
            "text": txt,
            "avg_logprob": seg.get("avg_logprob"),
            "no_speech_prob": seg.get("no_speech_prob"),
            "words": list(buf),
        })
        buf.clear()

    for i, w in enumerate(words):
        if buf:
            gap = w["start"] - buf[-1]["end"]
            cur_txt = "".join(x["word"] for x in buf).strip()
            cur_dur = buf[-1]["end"] - buf[0]["start"]
            prev_w = buf[-1]["word"].strip()
            if gap >= pause_sec:
                flush()
            elif SENT_END_RE.search(prev_w) and (len(cur_txt) >= 6 or cur_dur >= 1.2):
                flush()
            elif (len(cur_txt) >= max_chars or cur_dur >= max_dur) and (SOFT_BREAK_RE.search(prev_w) or gap >= 0.20):
                flush()
            elif len(cur_txt) >= hard_chars or cur_dur >= hard_dur:
                flush()
        buf.append(w)
        if i == len(words) - 1:
            flush()
    return out if out else [seg]


def _transcribe_slice(
    model: Any,
    clip: Any,
    offset_sec: float,
    end_bound_sec: float,
    use_vad: bool,
    filter_hallucinations: bool = False,
    batched_pipe: Any = None,
    batch_size: int = 8,
    *,
    own_start: float | None = None,
    own_end: float | None = None,
    own_end_inclusive: bool = True,
) -> list[dict[str, Any]]:
    if use_vad and batched_pipe is not None:
        segs_iter, _ = batched_pipe.transcribe(
            clip,
            language="ja",
            beam_size=5,
            batch_size=batch_size,
            word_timestamps=True,
            vad_parameters={"threshold": 0.22, "min_silence_duration_ms": 450},
        )
    else:
        kwargs: dict[str, Any] = {
            "language": "ja",
            "beam_size": 5,
            "word_timestamps": True,
            "condition_on_previous_text": False,
            "vad_filter": use_vad,
        }
        if use_vad:
            kwargs["vad_parameters"] = {"threshold": 0.25, "min_silence_duration_ms": 500}
        segs_iter, _ = model.transcribe(clip, **kwargs)

    lo_bound = own_start if own_start is not None else (offset_sec - 0.15)
    hi_bound = own_end if own_end is not None else (end_bound_sec + 0.15)

    def _in_owned(mid_t: float) -> bool:
        if own_start is not None and own_end is not None and not own_end_inclusive:
            return lo_bound <= mid_t < hi_bound
        return lo_bound <= mid_t <= hi_bound

    out: list[dict[str, Any]] = []
    for s in segs_iter:
        txt = s.text.strip()
        if not txt:
            continue
        lp = float(s.avg_logprob)
        nsp = float(s.no_speech_prob)
        if filter_hallucinations and (_is_mc_hallucination(txt, avg_logprob=lp, no_speech_prob=nsp) or lp < -1.35):
            continue

        orig_words = list(s.words or [])
        words = []
        for w in orig_words:
            ws_w = round(max(0.0, offset_sec + float(w.start)), 3)
            we_w = round(max(ws_w, offset_sec + float(w.end)), 3)
            if _in_owned(0.5 * (ws_w + we_w)):
                words.append({
                    "start": ws_w,
                    "end": we_w,
                    "word": w.word,
                    "probability": round(float(w.probability), 4),
                })

        # Never resurrect completely out-of-bounds segments via raw fallback.
        if orig_words and not words:
            continue

        ws = words[0]["start"] if words else round(max(0.0, offset_sec + float(s.start)), 3)
        we = words[-1]["end"] if words else round(max(ws, offset_sec + float(s.end)), 3)
        if not orig_words and not _in_owned(0.5 * (ws + we)):
            continue
        if we - ws < 0.15:
            continue

        seg_text = "".join(w["word"] for w in words).strip() if words else txt
        if not seg_text:
            continue
        if filter_hallucinations and _is_mc_hallucination(seg_text, avg_logprob=lp, no_speech_prob=nsp):
            continue

        raw_seg = {
            "id": -1,
            "start": ws,
            "end": we,
            "text": seg_text,
            "avg_logprob": round(lp, 4),
            "no_speech_prob": round(nsp, 4),
            "words": words,
        }
        if use_vad and batched_pipe is not None:
            out.extend(split_batched_segment_by_words(raw_seg))
        else:
            out.append(raw_seg)
    return out


_WORKER_MODEL: Any = None
_WORKER_BATCHED: Any = None


def _init_chunk_worker(proj_dir_str: str, cpu_threads: int, use_batched: bool) -> None:
    global _WORKER_MODEL, _WORKER_BATCHED
    _setup_mc_env(Path(proj_dir_str))
    activate_silero_v63()
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    _WORKER_MODEL = WhisperModel(
        "large-v3-turbo",
        device="cpu",
        compute_type="int8",
        cpu_threads=cpu_threads,
        num_workers=1,
        local_files_only=True,
    )
    _WORKER_BATCHED = BatchedInferencePipeline(model=_WORKER_MODEL) if use_batched else None


def _load_chunk_mono_16k(wav_str: str, pad_c0: float, pad_c1: float) -> tuple[Any, int]:
    import soundfile as sf

    info = sf.info(wav_str)
    if int(info.samplerate) == 16000:
        start_frame = max(0, int(round(pad_c0 * 16000)))
        stop_frame = min(info.frames, int(round(pad_c1 * 16000)))
        y, sr = sf.read(wav_str, start=start_frame, stop=stop_frame, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        return y, int(sr)
    y_full, sr = load_mono_16k(wav_str, allow_resample=True)
    s0 = max(0, int(round(pad_c0 * sr)))
    s1 = min(len(y_full), int(round(pad_c1 * sr)))
    return y_full[s0:s1], sr


def _run_chunk_job(
    job: tuple[str, float, float, float, bool, bool, bool, int, bool],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    wav_str, c0, c1, total_dur, is_last_chunk, use_vad, do_gap, batch_size, filter_applause = job

    # Pad chunk audio by ±1.0s so boundary words & VAD states are never hard-cut,
    # then clip emitted tokens strictly back to the owned [c0, c1] interval.
    pad_c0 = max(0.0, c0 - 1.0)
    pad_c1 = min(total_dur, c1 + 1.0)
    y, sr = _load_chunk_mono_16k(wav_str, pad_c0, pad_c1)

    orig = _transcribe_slice(
        _WORKER_MODEL,
        y,
        pad_c0,
        pad_c1,
        use_vad=use_vad,
        filter_hallucinations=not use_vad,
        batched_pipe=_WORKER_BATCHED if use_vad else None,
        batch_size=batch_size,
        own_start=c0,
        own_end=c1,
        own_end_inclusive=is_last_chunk,
    )
    added: list[dict[str, Any]] = []
    skipped_applause = 0
    if use_vad and do_gap:
        rel_orig = [{"start": s["start"] - pad_c0, "end": s["end"] - pad_c0} for s in orig]
        gaps, skipped_applause = find_vad_gaps(y, sr, rel_orig, filter_applause=filter_applause)
        for g0, g1 in gaps:
            abs_g0, abs_g1 = pad_c0 + g0, pad_c0 + g1
            if abs_g1 <= c0 or abs_g0 >= c1:
                continue
            clip = y[int(g0 * sr) : int(g1 * sr)]
            if len(clip) < int(sr * 0.5):
                continue
            gap_segs = _transcribe_slice(
                _WORKER_MODEL,
                clip,
                abs_g0,
                abs_g1,
                use_vad=False,
                filter_hallucinations=True,
                own_start=max(c0, abs_g0 - 0.15),
                own_end=min(c1, abs_g1 + 0.15),
                own_end_inclusive=is_last_chunk,
            )
            for seg in gap_segs:
                if seg["end"] - seg["start"] < 0.15:
                    continue
                if _has_major_overlap(seg, orig) or _has_major_overlap(seg, added):
                    continue
                seg["recovered_vad_gap"] = True
                added.append(seg)
    return orig, added, skipped_applause


def transcribe_chapter_single(
    model: Any,
    batched_pipe: Any,
    wav_path: Path,
    use_vad: bool,
    do_gap: bool,
    batch_size: int = 8,
    filter_applause: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float, int]:
    y, sr = load_mono_16k(wav_path, allow_resample=True)
    dur = len(y) / float(sr)

    if not use_vad:
        islands = find_energy_islands_non_vad(y, sr)
        all_segs: list[dict[str, Any]] = []
        for g0, g1 in islands:
            clip = y[int(g0 * sr) : int(g1 * sr)]
            if len(clip) < int(sr * 0.35):
                continue
            segs = _transcribe_slice(model, clip, g0, g1, use_vad=False, filter_hallucinations=True)
            for s in segs:
                if _has_major_overlap(s, all_segs):
                    continue
                all_segs.append(s)
        return all_segs, [], dur, 0

    orig = _transcribe_slice(
        model,
        y,
        0.0,
        dur,
        use_vad=True,
        filter_hallucinations=False,
        batched_pipe=batched_pipe,
        batch_size=batch_size,
    )
    added: list[dict[str, Any]] = []
    skipped_applause = 0
    if do_gap:
        gaps, skipped_applause = find_vad_gaps(y, sr, orig, filter_applause=filter_applause)
        for g0, g1 in gaps:
            clip = y[int(g0 * sr) : int(g1 * sr)]
            if len(clip) < int(sr * 0.5):
                continue
            for seg in _transcribe_slice(model, clip, g0, g1, use_vad=False, filter_hallucinations=True):
                if seg["end"] - seg["start"] < 0.15:
                    continue
                if _has_major_overlap(seg, orig) or _has_major_overlap(seg, added):
                    continue
                seg["recovered_vad_gap"] = True
                added.append(seg)
    return orig, added, dur, skipped_applause


def _hira_to_kata(s: str) -> str:
    return "".join(chr(ord(c) + 0x60) if 0x3041 <= ord(c) <= 0x3096 else c for c in s).replace(" ", "").replace("　", "")


def build_haas_keywords(glossary_path: Path | None) -> str:
    """Build Haas-ja-v1.0 `--keywords` lines (`Written=Reading1,Reading2`) generically from mc_glossary.json."""
    if not glossary_path or not glossary_path.exists():
        return ""
    g = read_json(glossary_path)
    if not isinstance(g, dict):
        return ""
    entries: dict[str, list[str]] = {}

    def add(written: str, readings: list[str] | None = None) -> None:
        w = re.sub(r"\s+", " ", str(written or "")).strip()
        if len(w) < 2:
            return
        rs = [r.strip() for r in (readings or []) if r and r.strip() and r.strip() != w]
        bucket = entries.setdefault(w, [])
        for r in rs:
            if r not in bucket:
                bucket.append(r)

    def parse_jp_and_reading(raw: str) -> None:
        for chunk in re.split(r"\s*/\s*", str(raw or "")):
            chunk = chunk.strip()
            if not chunk:
                continue
            m = re.match(r"^(.+?)\s*[（(]([^）)]+)[）)]\s*$", chunk)
            if m:
                w = m.group(1).strip()
                rds = [_hira_to_kata(x.strip()) for x in re.split(r"[,、/・\s]+", m.group(2)) if x.strip()]
                add(w, rds)
            else:
                add(chunk)

    for m in g.get("members", []):
        if not isinstance(m, dict):
            continue
        if m.get("cast_jp"):
            add(m["cast_jp"], [_hira_to_kata(m.get("cast_kana", ""))] if m.get("cast_kana") else None)
        if m.get("character_full_jp"):
            add(m["character_full_jp"], [_hira_to_kata(m.get("character_full_kana", ""))] if m.get("character_full_kana") else None)
        if m.get("character_stage"):
            add(m["character_stage"], [_hira_to_kata(m.get("character_stage_kana", ""))] if m.get("character_stage_kana") else None)
        if m.get("character_stage_kana"):
            k = str(m["character_stage_kana"]).strip()
            add(k, [_hira_to_kata(k)])
        for nk in (m.get("cast_nicknames") or []) + (m.get("character_nicknames") or []):
            jp = str(nk.get("jp", "")).strip() if isinstance(nk, dict) else str(nk).strip()
            if jp:
                add(jp, [_hira_to_kata(jp)])

    for item in g.get("band_terms_and_catchphrases", []):
        if isinstance(item, dict) and item.get("jp"):
            rd = _hira_to_kata(item["reading"]) if item.get("reading") else ""
            if "/" not in item["jp"] and len(item["jp"]) <= 18:
                add(item["jp"], [rd] if rd else None)

    for trap in g.get("asr_homophone_traps_rule11", []):
        if not isinstance(trap, dict):
            continue
        cjp = str(trap.get("correct_jp", "")).strip()
        if not cjp:
            continue
        parts = [p.strip() for p in re.split(r"\s*/\s*", cjp) if p.strip()]
        if len(parts) == 1:
            m = re.match(r"^(.+?)\s*[（(]([^）)]+)[）)]\s*$", parts[0])
            w = m.group(1).strip() if m else parts[0]
            if len(w) <= 18:
                rds: list[str] = []
                if m:
                    rds.extend(_hira_to_kata(x.strip()) for x in re.split(r"[,、/]+", m.group(2)) if x.strip())
                for ex in trap.get("wrong_asr_examples", [])[:4]:
                    ex_s = str(ex).strip()
                    if ex_s and len(ex_s) <= 14:
                        rds.append(ex_s)
                        rds.append(_hira_to_kata(ex_s))
                add(w, rds)
        else:
            for p_item in parts:
                if len(p_item) <= 20:
                    parse_jp_and_reading(p_item)

    sections = g.get("sections") or {}
    if isinstance(sections, dict):
        for s_item in sections.get("song_titles_for_mc_recognition") or []:
            parse_jp_and_reading(str(s_item))
        for skey, sval in sections.items():
            if "specific" in skey and isinstance(sval, list):
                for entry in sval:
                    if isinstance(entry, dict) and entry.get("jp") and entry.get("reading"):
                        w = re.sub(r"^.*?「([^」]+)」.*$", r"\1", str(entry["jp"])).strip()
                        if 2 <= len(w) <= 18:
                            add(w, [_hira_to_kata(str(entry["reading"]))])

    lines = [f"{w}={','.join(rs[:6])}" if rs else w for w, rs in entries.items()]
    return "\n".join(lines)


def _remap_subseg_words(seg: dict[str, Any], new_text: str) -> None:
    """Keep ``seg['words']`` synchronized when Pass-2 glossary text updates ``seg['text']``."""
    old_words = seg.get("words") or []
    seg_s = float(seg["start"])
    seg_e = float(seg["end"])
    if not new_text:
        seg["words"] = []
        return
    if not old_words:
        seg["words"] = [{"start": round(seg_s, 3), "end": round(seg_e, 3), "word": new_text, "probability": None}]
        return

    char_t0: list[float] = []
    char_t1: list[float] = []
    char_prob: list[float | None] = []
    old_chars: list[str] = []
    for w in old_words:
        wt = str(w.get("word") or "")
        if not wt:
            continue
        w0 = float(w.get("start", seg_s))
        w1 = max(w0, float(w.get("end", w0)))
        dt = (w1 - w0) / len(wt)
        prob = w.get("probability")
        for ci, ch in enumerate(wt):
            old_chars.append(ch)
            char_t0.append(w0 + ci * dt)
            char_t1.append(w0 + (ci + 1) * dt)
            char_prob.append(prob)

    old_full = "".join(old_chars)
    if not old_full:
        seg["words"] = [{"start": round(seg_s, 3), "end": round(seg_e, 3), "word": new_text, "probability": None}]
        return

    n_old = len(old_full)
    sm = difflib.SequenceMatcher(None, old_full, new_text, autojunk=False)
    remapped: list[dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if j1 == j2:
            continue
        piece = new_text[j1:j2]
        if tag == "equal" and i2 > i1:
            t0 = char_t0[i1]
            t1 = char_t1[i2 - 1]
            probs = [p for p in char_prob[i1:i2] if isinstance(p, (int, float))]
            prob_out: float | None = round(sum(probs) / len(probs), 4) if probs else None
            remapped.append({"start": round(t0, 3), "end": round(max(t0, t1), 3), "word": piece, "probability": prob_out})
        elif i2 > i1:
            t0 = char_t0[i1]
            t1 = char_t1[i2 - 1]
            remapped.append({"start": round(t0, 3), "end": round(max(t0, t1), 3), "word": piece, "probability": None})
        else:
            # Pure insertion: anchor between neighboring old characters.
            anchor = char_t1[i1 - 1] if i1 > 0 else (char_t0[0] if n_old else seg_s)
            nxt = char_t0[i1] if i1 < n_old else seg_e
            t0 = min(anchor, seg_e)
            t1 = max(t0, min(seg_e, max(nxt, t0 + 0.04)))
            remapped.append({"start": round(t0, 3), "end": round(t1, 3), "word": piece, "probability": None})

    seg["words"] = remapped


def _reconcile_haas_kw_into_subsegs(subsegs: list[dict[str, Any]], kw_text: str) -> list[dict[str, Any]]:
    """Project Pass-2 glossary-corrected text onto Pass-1 timestamped sub-segments.

    Updates ``seg["words"]`` whenever ``seg["text"]`` changes, and drops sub-segments
    whose mapped span becomes empty instead of leaving stale Pass-1 text behind.
    Mutates ``subsegs`` in place and also returns the updated list.
    """
    kw_text = kw_text.strip()
    if not subsegs or not kw_text:
        return subsegs
    if len(subsegs) == 1:
        p1 = subsegs[0]["text"]
        if kw_text != p1:
            subsegs[0]["pass1_text"] = p1
            subsegs[0]["text"] = kw_text
            _remap_subseg_words(subsegs[0], kw_text)
        return subsegs

    p1_parts = [s["text"] for s in subsegs]
    p1_full = "".join(p1_parts)
    if not p1_full or kw_text == p1_full:
        return subsegs

    sm = difflib.SequenceMatcher(None, p1_full, kw_text, autojunk=False)
    char_map = [0] * (len(p1_full) + 1)
    for _tag, i1, i2, j1, j2 in sm.get_opcodes():
        span_i = max(1, i2 - i1)
        span_j = j2 - j1
        for k in range(i1, i2):
            char_map[k] = j1 + int(round((k - i1) * span_j / span_i))
        char_map[i2] = j2
    char_map[len(p1_full)] = len(kw_text)

    cursor = 0
    prev_j = 0
    kept: list[dict[str, Any]] = []
    for idx, seg in enumerate(subsegs):
        nxt_cursor = cursor + len(p1_parts[idx])
        j_end = len(kw_text) if idx == len(subsegs) - 1 else max(prev_j, min(len(kw_text), char_map[nxt_cursor]))
        mapped = kw_text[prev_j:j_end].strip()
        prev_j = j_end
        cursor = nxt_cursor

        if not mapped:
            # Absorbed/deleted in Pass-2: extend previous cue end slightly if contiguous, else drop cleanly.
            if kept and (float(seg["start"]) - float(kept[-1]["end"])) < 0.60:
                kept[-1]["end"] = max(float(kept[-1]["end"]), float(seg["end"]))
                if kept[-1].get("words"):
                    kept[-1]["words"][-1]["end"] = max(float(kept[-1]["words"][-1]["end"]), kept[-1]["end"])
            continue

        if mapped != seg["text"]:
            seg["pass1_text"] = seg["text"]
            seg["text"] = mapped
            _remap_subseg_words(seg, mapped)
        kept.append(seg)

    subsegs[:] = kept
    return subsegs


def _cap_keywords_for_argv(keywords: str, max_chars: int = MAX_HAAS_KEYWORDS_CHARS) -> str:
    if not keywords or len(keywords) <= max_chars:
        return keywords
    kept_lines: list[str] = []
    total = 0
    for line in keywords.splitlines():
        add_len = len(line) + (1 if kept_lines else 0)
        if total + add_len > max_chars:
            break
        kept_lines.append(line)
        total += add_len
    capped = "\n".join(kept_lines)
    print(
        f"[local-mc] WARNING: Truncated Haas --keywords from {len(keywords)} to {len(capped)} chars "
        f"({len(kept_lines)}/{len(keywords.splitlines())} entries) to stay below Windows argv limits.",
        file=sys.stderr,
        flush=True,
    )
    return capped


def _batch_haas_wav_files(
    wav_files: list[str],
    base_argv_chars: int,
    *,
    max_files: int = MAX_HAAS_BATCH_FILES,
    max_argv_chars: int = MAX_HAAS_ARGV_CHARS,
) -> list[list[str]]:
    batches: list[list[str]] = []
    cur: list[str] = []
    cur_chars = base_argv_chars
    for wf in wav_files:
        cost = len(wf) + 3  # quotes + space overhead in CreateProcessW command line
        if cur and (len(cur) >= max_files or cur_chars + cost > max_argv_chars):
            batches.append(cur)
            cur = []
            cur_chars = base_argv_chars
        cur.append(wf)
        cur_chars += cost
    if cur:
        batches.append(cur)
    return batches


def _align_haas_batch_outputs(batch: list[str], objs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Align speech.exe JSON outputs 1:1 with input ``batch`` WAV paths, failing on any drift."""
    if len(objs) != len(batch):
        raise RuntimeError(
            f"speech.exe output count mismatch: sent {len(batch)} WAV slice(s), got {len(objs)} JSON object(s)."
        )
    if all(isinstance(o.get("file"), str) and o["file"].strip() for o in objs):
        by_norm: dict[str, dict[str, Any]] = {}
        by_name: dict[str, dict[str, Any]] = {}
        for o in objs:
            raw_f = str(o["file"]).strip()
            p = Path(raw_f)
            by_norm[os.path.normcase(str(p.resolve())) if p.exists() else os.path.normcase(raw_f)] = o
            by_name[p.name.lower()] = o
        aligned: list[dict[str, Any]] = []
        matched_ids: set[int] = set()
        for wf in batch:
            p = Path(wf)
            cand = by_norm.get(os.path.normcase(str(p.resolve()))) or by_name.get(p.name.lower())
            if cand is None or id(cand) in matched_ids:
                raise RuntimeError(
                    f"speech.exe JSON 'file' field mismatch for slice '{p.name}' "
                    f"(returned files: {[o.get('file') for o in objs[:5]]})."
                )
            matched_ids.add(id(cand))
            aligned.append(cand)
        return aligned
    return objs


def _run_speech_haas(
    wav_files: list[str],
    device: str,
    cpu_threads: int,
    use_timestamps: bool,
    keywords: str,
) -> tuple[list[dict[str, Any]], str]:
    if not wav_files:
        return [], device

    safe_kw = "" if use_timestamps else _cap_keywords_for_argv(keywords)
    base_cmd_prefix = [
        str(SPEECH_EXE), "asr", str(HAAS_GGUF),
        "--device", device,
        "--threads", str(cpu_threads),
        "--format", "json",
    ]
    if use_timestamps:
        base_cmd_prefix.append("--timestamps")
    elif safe_kw:
        base_cmd_prefix += ["--keywords", safe_kw]

    base_chars = sum(len(arg) + 3 for arg in base_cmd_prefix) + 64
    batches = _batch_haas_wav_files(wav_files, base_chars)

    used_dev = device
    all_objs: list[dict[str, Any]] = []

    for b_idx, batch in enumerate(batches):
        attempts = [used_dev, "CPU"] if used_dev.upper() != "CPU" else ["CPU"]
        batch_objs: list[dict[str, Any]] | None = None
        for attempt_dev in attempts:
            cmd = [
                str(SPEECH_EXE), "asr", str(HAAS_GGUF),
                "--device", attempt_dev,
                "--threads", str(cpu_threads),
                "--format", "json",
            ]
            if use_timestamps:
                cmd.append("--timestamps")
            elif safe_kw:
                cmd += ["--keywords", safe_kw]
            cmd += batch

            try:
                proc = run_subprocess_utf8(cmd, capture_output=True, text=True)
            except OSError as exc:
                if attempt_dev.upper() == "CPU":
                    raise RuntimeError(
                        f"Failed to launch speech.exe on batch {b_idx + 1}/{len(batches)} "
                        f"({len(batch)} files, argv~{sum(len(a) for a in cmd)} chars): {exc}"
                    ) from exc
                print(f"[local-mc] Haas launch error on {attempt_dev} ({exc}), falling back to CPU...", flush=True)
                continue

            if proc.returncode in (0, 3):
                raw_lines = [l for l in proc.stdout.splitlines() if l.strip().startswith("{")]
                parsed: list[dict[str, Any]] = []
                for line_no, line in enumerate(raw_lines, 1):
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise RuntimeError(
                            f"Invalid JSON from speech.exe (batch {b_idx + 1}/{len(batches)}, line {line_no}): "
                            f"{exc} | snippet={line[:200]!r}"
                        ) from exc
                    if not isinstance(obj, dict):
                        raise RuntimeError(
                            f"Expected JSON object from speech.exe (batch {b_idx + 1}, line {line_no}), got {type(obj).__name__}"
                        )
                    parsed.append(obj)

                if proc.returncode == 3:
                    print(
                        f"[local-mc] WARNING: speech.exe exited rc=3 (max output length hit) on batch {b_idx + 1}/{len(batches)}.",
                        file=sys.stderr,
                        flush=True,
                    )
                try:
                    batch_objs = _align_haas_batch_outputs(batch, parsed)
                except RuntimeError as exc:
                    if attempt_dev.upper() == "CPU":
                        raise
                    print(f"[local-mc] Haas {attempt_dev} batch mismatch ({exc}), falling back to CPU...", flush=True)
                    continue
                used_dev = attempt_dev
                break

            if attempt_dev.upper() == "CPU":
                raise RuntimeError(
                    f"speech.exe haas failed on batch {b_idx + 1}/{len(batches)} (rc={proc.returncode}): "
                    f"{proc.stderr[:400]}"
                )
            print(f"[local-mc] Haas {attempt_dev} failed ({proc.stderr.strip()[:120]}), falling back to CPU...", flush=True)

        if batch_objs is None:
            raise RuntimeError(f"speech.exe produced no aligned output for batch {b_idx + 1}/{len(batches)}")
        all_objs.extend(batch_objs)

    if len(all_objs) != len(wav_files):
        raise RuntimeError(f"Haas aggregate count mismatch: expected {len(wav_files)}, got {len(all_objs)}")
    return all_objs, used_dev


def _extract_optional_float(obj: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for k in keys:
        val = obj.get(k)
        if val is None or isinstance(val, bool):
            continue
        try:
            f = float(val)
            if math.isfinite(f):
                return f
        except (TypeError, ValueError):
            continue
    return None


def compute_vocal_band_rms_db(
    clip: Any,
    sr: int = 16000,
    f_lo: float = 300.0,
    f_hi: float = 3400.0,
) -> float:
    """Return active 300-3400Hz vocal-band RMS in dBFS (Parseval-calibrated, p75 over 0.5s windows)."""
    import numpy as np

    arr = np.asarray(clip, dtype=np.float32).reshape(-1)
    if arr.size == 0 or sr <= 0:
        return -120.0
    win = min(arr.size, max(64, int(round(sr * 0.50))))
    hop = max(1, int(round(sr * 0.25)))
    hann = np.hanning(win).astype(np.float32)
    win_pwr_norm = float(np.mean(hann ** 2))
    if win_pwr_norm <= 1e-12:
        win_pwr_norm = 1.0
    freqs = np.fft.rfftfreq(win, d=1.0 / float(sr))
    band_mask = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(band_mask):
        return -120.0
    weights = np.full(freqs.shape, 2.0, dtype=np.float64)
    weights[0] = 1.0
    if win % 2 == 0:
        weights[-1] = 1.0

    frame_dbs: list[float] = []
    inv_denom = 1.0 / (float(win) * float(win) * win_pwr_norm)
    for st in range(0, max(1, arr.size - win + 1), hop):
        seg = arr[st : st + win]
        if seg.size < win:
            break
        spec = np.fft.rfft(seg * hann)
        pwr = (np.abs(spec).astype(np.float64) ** 2) * weights
        band_ms = float(np.sum(pwr[band_mask])) * inv_denom
        if band_ms <= 1e-12:
            frame_dbs.append(-120.0)
        else:
            frame_dbs.append(10.0 * math.log10(band_ms))
    if not frame_dbs:
        return -120.0
    return float(np.percentile(np.asarray(frame_dbs, dtype=np.float64), 75))


def detect_haas_anomalous_slices(
    slice_records: list[dict[str, Any]],
    *,
    y: Any = None,
    sr: int = 16000,
    chapter_p95_db: float | None = None,
    min_dur: float = 3.0,
    min_cps: float = 0.6,
    speech_db: float = -28.0,
) -> list[dict[str, Any]]:
    """Identify Haas slices likely dropped under loud cheering / heavy crowd noise.

    Triggers when a slice has duration >= ``min_dur``, active 300-3400Hz vocal-band RMS
    above the adaptive threshold, AND Haas returned empty or sparse text (``len(text)/dur < min_cps``).
    """
    if chapter_p95_db is not None and math.isfinite(chapter_p95_db):
        quiet_shift = max(0.0, -14.0 - float(chapter_p95_db))
        eff_thresh_db = max(-42.0, float(speech_db) - quiet_shift)
    else:
        eff_thresh_db = float(speech_db)

    anomalous: list[dict[str, Any]] = []
    for pos, rec in enumerate(slice_records):
        s_start = float(rec.get("start", 0.0))
        s_end = float(rec.get("end", s_start))
        s_dur = float(rec.get("dur", s_end - s_start))
        if s_dur < float(min_dur) or s_dur <= 0.0:
            continue

        raw_txt = rec.get("haas_text")
        if raw_txt is None:
            raw_txt = "".join(str(sg.get("text", "")) for sg in (rec.get("haas_subsegs") or []))
        h_txt = str(raw_txt).strip()
        cps = len(h_txt) / s_dur
        if h_txt and cps >= float(min_cps):
            continue

        v_db = rec.get("vocal_rms_db")
        if v_db is None:
            clip = rec.get("clip")
            clip_sr = int(rec.get("sr") or sr)
            if clip is None and y is not None:
                i0 = max(0, int(round(s_start * sr)))
                i1 = min(len(y), int(round(s_end * sr)))
                clip = y[i0:i1]
                clip_sr = sr
            elif clip is None and rec.get("wav_path"):
                clip, clip_sr = load_mono_16k(rec["wav_path"], allow_resample=True)
            v_db = compute_vocal_band_rms_db(clip, sr=clip_sr) if clip is not None else -120.0
        else:
            v_db = float(v_db)

        if v_db < eff_thresh_db:
            continue

        enriched = dict(rec)
        enriched.setdefault("idx", pos)
        enriched["haas_text"] = h_txt
        enriched["slice_dur"] = round(s_dur, 3)
        enriched["haas_cps"] = round(cps, 3)
        enriched["vocal_rms_db"] = round(v_db, 2)
        enriched["eff_thresh_db"] = round(eff_thresh_db, 2)
        enriched["anomaly_reason"] = "empty" if not h_txt else "sparse"
        anomalous.append(enriched)
    return anomalous


def _make_lazy_hybrid_whisper_factory(cpu_threads: int = 8) -> Any:
    """Create a lazy factory initializing ONE CPU INT8 faster-whisper large-v3-turbo instance on demand."""
    holder: dict[str, Any] = {"model": None}

    def _get_model() -> Any:
        if holder["model"] is None:
            from faster_whisper import WhisperModel

            t_load = time.perf_counter()
            holder["model"] = WhisperModel(
                "large-v3-turbo",
                device="cpu",
                compute_type="int8",
                cpu_threads=cpu_threads,
                num_workers=1,
                local_files_only=True,
            )
            print(
                f"[local-mc] Hybrid fallback lazily loaded faster-whisper large-v3-turbo INT8 ({cpu_threads}T) "
                f"in {time.perf_counter() - t_load:.2f}s",
                flush=True,
            )
        return holder["model"]

    return _get_model


def apply_hybrid_whisper_fallback(
    anomalous_slices: list[dict[str, Any]],
    *,
    whisper_model: Any = None,
    model_factory: Any = None,
    y: Any = None,
    sr: int = 16000,
    dur: float | None = None,
) -> tuple[dict[int, list[dict[str, Any]]], int]:
    """Re-transcribe ONLY anomalous Haas slices with Whisper and return richer replacements.

    Whisper is initialized lazily via ``model_factory`` ONLY when ``anomalous_slices`` is non-empty.
    Each replacement segment is tagged ``engine_fallback = "whisper_hybrid"`` while preserving real
    Whisper ``avg_logprob``, ``no_speech_prob``, and word ``probability`` values.
    """
    if not anomalous_slices:
        return {}, 0

    model = whisper_model
    if model is None:
        if model_factory is None:
            raise ValueError("apply_hybrid_whisper_fallback requires whisper_model or model_factory")
        model = model_factory()

    total_dur = float(dur) if dur is not None else (len(y) / float(sr) if y is not None and sr > 0 else None)
    replacements: dict[int, list[dict[str, Any]]] = {}
    replaced = 0

    for rec in anomalous_slices:
        idx = int(rec["idx"])
        orig_a = float(rec.get("start", 0.0))
        orig_b = float(rec.get("end", orig_a))
        p0 = float(rec.get("pad_start", orig_a))
        p1 = float(rec.get("pad_end", orig_b))
        left_cut = bool(rec.get("left_cut", False))
        right_cut = bool(rec.get("right_cut", False))
        h_txt = str(rec.get("haas_text") or "").strip()

        clip = rec.get("clip")
        if clip is None and y is not None:
            i0 = max(0, int(round(p0 * sr)))
            i1 = min(len(y), int(round(p1 * sr)))
            clip = y[i0:i1]
        elif clip is None and rec.get("wav_path"):
            clip, _ = load_mono_16k(rec["wav_path"], allow_resample=True)
        if clip is None or len(clip) < int(0.15 * sr):
            continue

        max_bound = total_dur if total_dur is not None else p1
        own_lo = orig_a if left_cut else max(0.0, orig_a - 0.05)
        own_hi = orig_b if right_cut else min(max_bound, orig_b + 0.05)

        w_segs = _transcribe_slice(
            model,
            clip,
            p0,
            p1,
            use_vad=False,
            filter_hallucinations=True,
            own_start=own_lo,
            own_end=own_hi,
            own_end_inclusive=not right_cut,
        )
        w_txt = "".join(str(sg.get("text", "")) for sg in w_segs).strip()
        if not w_segs or len(w_txt) <= len(h_txt):
            continue

        for sg in w_segs:
            sg["engine_fallback"] = "whisper_hybrid"
            if h_txt:
                sg["haas_text"] = h_txt
        replacements[idx] = w_segs
        replaced += 1

    return replacements, replaced


def transcribe_chapter_haas(
    wav_path: Path,
    proj_dir: Path,
    use_vad: bool,
    do_gap: bool,
    filter_applause: bool = True,
    keywords: str = "",
    device: str = "Vulkan0",
    cpu_threads: int = 8,
    max_span_sec: float = 10.0,
    mc_id: str = "",
    *,
    hybrid_whisper_fallback: bool = True,
    hybrid_min_dur: float = 3.0,
    hybrid_min_cps: float = 0.6,
    hybrid_speech_db: float = -28.0,
    hybrid_model_factory: Any = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float, int, str]:
    """2-pass Haas-ja-v1.0 MC engine: Silero v6.3 + applause-gated gaps -> <=10s valley split
    -> Pass 1 (--timestamps) + Pass 2 (--keywords) reconciled onto Pass-1 word timestamps,
    with optional slice-level Whisper hybrid fallback on loud-cheering/dropped slices."""
    import soundfile as sf

    if max_span_sec < 2.0:
        raise ValueError(f"--haas-max-span must be >= 2.0, got {max_span_sec}")

    y, sr = load_mono_16k(wav_path, allow_resample=True)
    dur = len(y) / float(sr)
    times_rms, rms_db = compute_rms_envelope(y, sr, hop_sec=0.05, win_sec=0.10)

    skipped_applause = 0
    # (orig_a, orig_b, is_gap, left_is_cut, right_is_cut)
    slice_specs: list[tuple[float, float, bool, bool, bool]] = []

    def _append_split_spans(spans: list[tuple[float, float]], *, is_gap: bool, min_dur: float) -> None:
        for raw_a, raw_b in spans:
            parts = split_spans_at_valleys([(raw_a, raw_b)], rms_db, times_rms, max_span=max_span_sec, overlap=0.0, hop_sec=0.05)
            for p_idx, (pa, pb) in enumerate(parts):
                if pb - pa >= min_dur:
                    slice_specs.append((pa, pb, is_gap, p_idx > 0, p_idx < len(parts) - 1))

    if use_vad:
        activate_silero_v63()
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        vad_opts = VadOptions(threshold=0.22, min_silence_duration_ms=450, speech_pad_ms=250)
        chunks = get_speech_timestamps(y, vad_options=vad_opts, sampling_rate=16000)
        vad_spans = [(c["start"] / 16000.0, c["end"] / 16000.0) for c in chunks]
        merged_vad: list[tuple[float, float]] = []
        for a, b in sorted(vad_spans):
            if merged_vad and (a - merged_vad[-1][1]) < 0.25 and (b - merged_vad[-1][0]) <= max_span_sec:
                merged_vad[-1] = (merged_vad[-1][0], max(merged_vad[-1][1], b))
            else:
                merged_vad.append((a, b))
        _append_split_spans(merged_vad, is_gap=False, min_dur=0.20)
        if do_gap:
            vad_as_segs = [{"start": a, "end": b} for a, b in vad_spans]
            gaps, skipped_applause = find_vad_gaps(y, sr, vad_as_segs, filter_applause=filter_applause)
            _append_split_spans(gaps, is_gap=True, min_dur=0.35)
    else:
        islands = find_energy_islands_non_vad(y, sr)
        _append_split_spans(islands, is_gap=False, min_dur=0.25)

    if not slice_specs:
        return [], [], dur, skipped_applause, device

    slice_specs.sort(key=lambda x: (x[0], x[1], x[2]))
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", mc_id or wav_path.stem).strip("_") or "mc"
    sdir = proj_dir / "tmp" / "haas_slices" / f"{slug}_{os.getpid()}"
    sdir.mkdir(parents=True, exist_ok=True)

    wav_files: list[str] = []
    meta_list: list[tuple[float, float, float, float, bool, bool, bool]] = []
    try:
        for idx, (a, b, is_gap, left_cut, right_cut) in enumerate(slice_specs):
            p0 = max(0.0, a - 0.15)
            p1 = min(dur, b + 0.15)
            clip = y[int(round(p0 * sr)) : int(round(p1 * sr))]
            if len(clip) < int(0.15 * sr):
                continue
            f = sdir / f"s_{idx:04d}.wav"
            sf.write(str(f), clip, sr, subtype="PCM_16")
            wav_files.append(str(f))
            meta_list.append((p0, p1, a, b, is_gap, left_cut, right_cut))

        if not wav_files:
            return [], [], dur, skipped_applause, device

        # Pass 1: exact token-level timestamps (speech.cpp forbids combining --timestamps with --keywords).
        p1_objs, used_dev = _run_speech_haas(wav_files, device=device, cpu_threads=cpu_threads, use_timestamps=True, keywords="")
        # Pass 2: glossary-boosted written text (same slices, same device).
        p2_objs: list[dict[str, Any]] = []
        if keywords:
            p2_objs, _ = _run_speech_haas(wav_files, device=used_dev, cpu_threads=cpu_threads, use_timestamps=False, keywords=keywords)

        def _build_slice_subsegs(idx: int) -> tuple[bool, list[dict[str, Any]]]:
            p1 = p1_objs[idx]
            p0, _p1_end, orig_a, orig_b, is_gap, left_cut, right_cut = meta_list[idx]
            p1_txt = str(p1.get("text", "")).strip()
            p2_txt = str(p2_objs[idx].get("text", "")).strip() if idx < len(p2_objs) else ""
            if not p1_txt and not p2_txt:
                return is_gap, []
            if (is_gap or not use_vad) and _is_mc_hallucination(p2_txt or p1_txt):
                return is_gap, []

            raw_tokens = p1.get("tokens") or []
            own_lo = orig_a if left_cut else max(0.0, orig_a - 0.05)
            own_hi = orig_b if right_cut else min(dur, orig_b + 0.05)

            words: list[dict[str, Any]] = []
            for tk in raw_tokens:
                if not isinstance(tk, dict):
                    continue
                w_txt = str(tk.get("text", ""))
                st = tk.get("start")
                en = tk.get("end")
                if not w_txt or st is None or en is None:
                    continue
                ws = round(min(dur, max(0.0, p0 + float(st))), 3)
                if ws >= dur:
                    continue
                we = round(min(dur, p0 + float(en)), 3)
                if we <= ws:
                    we = round(min(dur, ws + 0.04), 3)
                if we <= ws:
                    continue
                mid_t = 0.5 * (ws + we)
                in_owned = (mid_t >= own_lo) and ((mid_t < own_hi) if right_cut else (mid_t <= own_hi))
                if not in_owned:
                    continue
                tk_prob = _extract_optional_float(tk, ("probability", "prob", "score", "confidence"))
                words.append({
                    "start": ws,
                    "end": we,
                    "word": w_txt,
                    "probability": round(tk_prob, 4) if tk_prob is not None else None,
                })

            # Do not resurrect out-of-bounds slices when tokens existed but all fell outside [orig_a, orig_b].
            if raw_tokens and not words:
                return is_gap, []

            ws_seg = words[0]["start"] if words else round(min(dur, max(0.0, orig_a)), 3)
            we_seg = words[-1]["end"] if words else round(min(dur, max(ws_seg, orig_b)), 3)
            if we_seg - ws_seg < 0.15:
                return is_gap, []

            seg_txt = "".join(w["word"] for w in words).strip() if words else p1_txt
            if not seg_txt:
                return is_gap, []

            real_lp = _extract_optional_float(p1, ("avg_logprob", "logprob"))
            real_nsp = _extract_optional_float(p1, ("no_speech_prob",))
            raw_seg = {
                "id": -1,
                "start": ws_seg,
                "end": we_seg,
                "text": seg_txt,
                "avg_logprob": round(real_lp, 4) if real_lp is not None else None,
                "no_speech_prob": round(real_nsp, 4) if real_nsp is not None else None,
                "words": words,
            }
            subsegs = split_batched_segment_by_words(raw_seg)
            if p2_txt:
                _reconcile_haas_kw_into_subsegs(subsegs, p2_txt)
            return is_gap, subsegs

        slice_results: list[tuple[bool, list[dict[str, Any]]]] = []
        slice_records: list[dict[str, Any]] = []
        for idx in range(len(p1_objs)):
            is_gap, subsegs = _build_slice_subsegs(idx)
            slice_results.append((is_gap, subsegs))
            p0, p1_end, orig_a, orig_b, _ig, left_cut, right_cut = meta_list[idx]
            slice_records.append({
                "idx": idx,
                "wav_path": wav_files[idx],
                "pad_start": p0,
                "pad_end": p1_end,
                "start": orig_a,
                "end": orig_b,
                "is_gap": is_gap,
                "left_cut": left_cut,
                "right_cut": right_cut,
                "haas_text": "".join(str(sg.get("text", "")) for sg in subsegs).strip(),
                "haas_subsegs": subsegs,
            })

        if hybrid_whisper_fallback and slice_records:
            chapter_p95_db = estimate_p95_db(rms_db) if len(rms_db) > 0 else None
            anomalous = detect_haas_anomalous_slices(
                slice_records,
                y=y,
                sr=sr,
                chapter_p95_db=chapter_p95_db,
                min_dur=hybrid_min_dur,
                min_cps=hybrid_min_cps,
                speech_db=hybrid_speech_db,
            )
            if anomalous:
                factory = hybrid_model_factory or _make_lazy_hybrid_whisper_factory(cpu_threads=cpu_threads)
                replacements, replaced_cnt = apply_hybrid_whisper_fallback(
                    anomalous,
                    model_factory=factory,
                    y=y,
                    sr=sr,
                    dur=dur,
                )
                for r_idx, w_segs in replacements.items():
                    orig_is_gap, _ = slice_results[r_idx]
                    slice_results[r_idx] = (orig_is_gap, w_segs)
                print(
                    f"[local-mc] {mc_id or wav_path.stem}: Haas->Whisper hybrid fallback checked "
                    f"{len(anomalous)} anomalous slice(s), replaced {replaced_cnt}",
                    flush=True,
                )
    finally:
        shutil.rmtree(sdir, ignore_errors=True)

    # Phase 1: populate & deduplicate ALL orig_segs (is_gap=False) FIRST.
    orig_segs: list[dict[str, Any]] = []
    pending_gap_subsegs: list[dict[str, Any]] = []
    for is_gap, subsegs in slice_results:
        if not subsegs:
            continue
        if is_gap:
            pending_gap_subsegs.extend(subsegs)
        else:
            for sg in subsegs:
                if _has_major_overlap(sg, orig_segs):
                    continue
                orig_segs.append(sg)

    # Phase 2: deduplicate ALL is_gap segments against BOTH orig_segs AND prior added_segs.
    added_segs: list[dict[str, Any]] = []
    for sg in pending_gap_subsegs:
        if _has_major_overlap(sg, orig_segs) or _has_major_overlap(sg, added_segs):
            continue
        sg["recovered_vad_gap"] = True
        added_segs.append(sg)

    return orig_segs, added_segs, dur, skipped_applause, used_dev


def rebuild_merged_outputs(
    mc_segments: list[dict[str, Any]],
    out_dir: Path,
    trap_re: re.Pattern[str],
    glossary_loaded: bool,
) -> tuple[int, Path]:
    """Always merge summary & review list across ALL existing chapter JSONs (never overwrite prior runs)."""
    flagged = 0
    summary: list[dict[str, Any]] = []
    body_lines: list[str] = []
    total_infer = 0.0
    engines_seen: set[str] = set()

    for m in mc_segments:
        mid = str(m["mc_id"])
        out_json = out_dir / f"{mid}_whisper_mc.json"
        if not out_json.exists():
            continue
        res = read_json(out_json)
        model_str = str(res.get("model") or "faster-whisper-large-v3-turbo-int8-cpu")
        if "haas" in model_str.lower():
            engines_seen.add("Haas-ja-v1.0")
        else:
            engines_seen.add("faster-whisper large-v3-turbo")

        abs0 = float(res.get("abs_start_sec", m.get("abs_start_sec", 0.0)) or 0.0)
        merged = res.get("segments", [])
        gap_cnt = int(res.get("vad_gap_recovery_added", sum(1 for s in merged if s.get("recovered_vad_gap"))))
        vad_cnt = max(0, len(merged) - gap_cnt)
        inf_sec = float(res.get("infer_sec", 0.0))
        total_infer += inf_sec

        missing_conf_cnt = sum(1 for s in merged if s.get("avg_logprob") is None)
        p1_p2_diff_cnt = 0
        hybrid_whisper_cnt = 0
        if missing_conf_cnt > 0:
            body_lines.append(
                f"# [NO_CONF {mid}] {missing_conf_cnt}/{len(merged)} segments omit avg_logprob "
                f"(model={model_str}; LOW_LP gate inactive — inspect P1_P2_DIFF / VAD_GAP / TRAP & spot-check)"
            )

        for s in merged:
            txt = str(s.get("text", "")).strip()
            lp = s.get("avg_logprob")
            p1_txt = s.get("pass1_text")
            is_hybrid = s.get("engine_fallback") == "whisper_hybrid"
            if is_hybrid:
                hybrid_whisper_cnt += 1
            tags: list[str] = []
            if lp is not None and float(lp) < -0.50:
                tags.append("LOW_LP")
            if p1_txt and str(p1_txt).strip() != txt:
                tags.append("P1_P2_DIFF")
                p1_p2_diff_cnt += 1
            if s.get("recovered_vad_gap"):
                tags.append("VAD_GAP")
            if trap_re.search(txt):
                tags.append("TRAP")
            if tags or is_hybrid:
                if lp is None:
                    tags.append("NO_CONF")
                flagged += 1
                lp_str = f"{float(lp):5.2f}" if lp is not None else "  N/A"
                extra = f" (p1={str(p1_txt).strip()})" if "P1_P2_DIFF" in tags and p1_txt else ""
                tag_part = f" | {'+'.join(tags)}" if tags else ""
                hybrid_part = " [HYBRID_WHISPER]" if is_hybrid else ""
                body_lines.append(
                    f"[{mid} {s['start']:7.2f}-{s['end']:7.2f}s (abs {abs0 + s['start']:7.2f}s) "
                    f"| lp={lp_str}{tag_part}]{hybrid_part} {txt}{extra}"
                )

        summary.append({
            "mc_id": mid,
            "model": model_str,
            "track_type": res.get("track_type") or m.get("track_type") or m.get("type") or "mc",
            "use_vad": res.get("use_vad", True),
            "batched": res.get("batched", False),
            "vad_segs": vad_cnt,
            "gap_recovered": gap_cnt,
            "skipped_applause_gaps": int(res.get("skipped_applause_gaps", 0)),
            "missing_confidence_segs": missing_conf_cnt,
            "p1_p2_diff_segs": p1_p2_diff_cnt,
            "hybrid_whisper_segs": hybrid_whisper_cnt,
            "total_segs": len(merged),
            "infer_sec": round(inf_sec, 2),
            "path": str(out_json),
        })

    engine_hdr = " + ".join(sorted(engines_seen)) if engines_seen else "no completed MCs"
    review_lines = [
        f"# MC Review List (Pure Local: {engine_hdr} + Silero VAD / non-VAD energy slicing + vocal-gated Rule #11 gap recovery)",
        "# Flags: LOW_LP (avg_logprob < -0.50), NO_CONF (engine omitted avg_logprob), P1_P2_DIFF (Haas Pass-1 vs Pass-2 divergence), [HYBRID_WHISPER] (slice auto-fell back from Haas to Whisper), VAD_GAP (recovered from Silero VAD gap), TRAP (mc_glossary homophone/proper-noun match).",
        "# Cross-check against research/mc_glossary.json & audio/chapters_16k/*.wav (and check Contact Sheet keyframes at speaker transitions!).\n",
        *body_lines,
    ]

    review_path = out_dir / "mc_review_list.txt"
    atomic_write_text(review_path, "\n".join(review_lines) + "\n", encoding="utf-8")

    sum_path = out_dir / "local_mc_summary.json"
    atomic_write_json(
        sum_path,
        {
            "backend": "pure_local",
            "engines": sorted(engines_seen),
            "glossary_loaded": glossary_loaded,
            "total_sec": round(total_infer, 2),
            "flagged": flagged,
            "mcs": summary,
        },
    )
    return flagged, review_path


def _resolve_mc_wav_path(proj: Path, m: dict[str, Any], mid: str) -> Path:
    if bool(m.get("noisy")):
        candidates = [proj / "audio" / "vocals_16k" / f"{mid}_vocals.wav"]
        cid_norm = normalize_chapter_id(m.get("chapter_id") or mid)
        if cid_norm and cid_norm != mid:
            candidates.append(proj / "audio" / "vocals_16k" / f"{cid_norm}_vocals.wav")
        for voc_cand in candidates:
            if voc_cand.exists():
                print(f"[local-mc] {mid}: noisy=True -> using separated vocals {voc_cand.name}", flush=True)
                return voc_cand

    wav_rel = m.get("wav_16k_path") or f"audio/chapters_16k/{mid}.wav"
    wav_path = (proj / wav_rel) if not Path(wav_rel).is_absolute() else Path(wav_rel)
    if not wav_path.exists():
        alt = proj / "audio" / "mc_clips" / f"{mid}.wav"
        if alt.exists():
            wav_path = alt
    if not wav_path.exists():
        raise FileNotFoundError(f"Missing MC audio WAV for '{mid}': {wav_path}")
    return wav_path


def main() -> int:
    p = argparse.ArgumentParser(
        description="Pure-local MC / narration ASR with Haas-ja-v1.0 / BatchedInferencePipeline, applause-filtered gap recovery & incremental merge."
    )
    p.add_argument("--proj-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--glossary", type=Path, default=None)
    p.add_argument("--chapters", type=str, default=None, help="Comma-separated mc_id/chapter_id subset, e.g. ch01,ch23")
    p.add_argument("--skip-existing", action="store_true", help="Skip chapters whose *_whisper_mc.json already exists")
    p.add_argument("--workers", type=int, default=1, help="Parallel worker processes for long-MC chunks (Whisper mode; default 1)")
    p.add_argument("--cpu-threads", type=int, default=8, help="CPU threads per worker process (default 8 when --workers 1, use 4 when --workers 2)")
    p.add_argument("--no-batched", action="store_true", help="Disable BatchedInferencePipeline on VAD MC chapters (Whisper mode)")
    p.add_argument("--batch-size", type=int, default=8, help="Batch size for BatchedInferencePipeline (default 8)")
    p.add_argument("--no-applause-filter", action="store_true", help="Disable 300-3400Hz spectral applause filter on VAD gaps")
    p.add_argument("--chunk-threshold-sec", type=float, default=360.0, help="Split MC chapters longer than this (sec) when --workers > 1")
    p.add_argument("--chunk-target-sec", type=float, default=210.0, help="Target sub-chunk duration (sec) for long MCs")
    p.add_argument("--engine", choices=("auto", "haas", "whisper"), default="auto", help="ASR engine: auto (Haas-ja-v1.0 Vulkan 2-pass if installed, else Whisper), haas, or whisper")
    p.add_argument("--haas-device", type=str, default="Vulkan0", help="speech.cpp device for Haas engine (default Vulkan0, auto-fallback CPU)")
    p.add_argument("--haas-max-span", type=float, default=10.0, help="Max slice duration (sec) for Haas FastConformer (>= 2.0, default 10.0)")
    p.add_argument("--no-haas-keywords", action="store_true", help="Skip Haas Pass-2 glossary --keywords boosting")
    p.add_argument(
        "--hybrid-whisper-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-fallback anomalous loud-cheering/dropped Haas slices to lazy CPU faster-whisper (default: enabled under --engine auto/haas; ignored under --engine whisper)",
    )
    p.add_argument("--hybrid-min-dur", type=float, default=3.0, help="Min slice duration (sec) for Haas->Whisper hybrid anomaly detection (default 3.0)")
    p.add_argument("--hybrid-min-cps", type=float, default=0.6, help="Min chars/sec threshold below which a speech-active Haas slice triggers Whisper fallback (default 0.6)")
    p.add_argument("--hybrid-speech-db", type=float, default=-28.0, help="Active 300-3400Hz vocal-band RMS threshold in dBFS (adapts downward for quiet masters; default -28.0)")
    p.add_argument("--no-vad-types", type=str, default="narration,relay,curtain_call,spoken", help="Comma-separated track_types that bypass Silero VAD")
    p.add_argument("--skip-gap-recovery", action="store_true")
    args = p.parse_args()

    if args.haas_max_span < 2.0:
        p.error(f"--haas-max-span must be >= 2.0, got {args.haas_max_span}")
    if args.hybrid_min_dur < 0.0:
        p.error(f"--hybrid-min-dur must be >= 0.0, got {args.hybrid_min_dur}")
    if args.hybrid_min_cps < 0.0:
        p.error(f"--hybrid-min-cps must be >= 0.0, got {args.hybrid_min_cps}")

    proj = args.proj_dir.resolve()
    _setup_mc_env(proj)

    import soundfile as sf

    haas_available = SPEECH_EXE.exists() and HAAS_GGUF.exists()
    use_haas = (args.engine == "haas") or (args.engine == "auto" and haas_available)
    if args.engine == "haas" and not haas_available:
        raise SystemExit(f"--engine haas requested but missing {SPEECH_EXE} or {HAAS_GGUF}")

    out_dir = args.out_dir or (proj / "mc_asr")
    glossary_p = args.glossary or (proj / "research" / "mc_glossary.json")
    if not glossary_p.exists() and (proj.parent / "research" / "mc_glossary.json").exists():
        glossary_p = proj.parent / "research" / "mc_glossary.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest, _ = load_manifest(proj, explicit=args.manifest)
    mc_segments = manifest.get("mc_segments") or []
    if not mc_segments:
        print("[local-mc] No mc_segments in manifest.json; nothing to transcribe.", flush=True)
        return 0

    ch_map: dict[str, dict[str, Any]] = {}
    for ch in manifest.get("chapters") or []:
        if isinstance(ch, dict):
            raw_id = ch.get("chapter_id") or ch.get("id")
            if raw_id is not None:
                ch_map[str(raw_id).strip()] = ch
                norm_id = normalize_chapter_id(raw_id)
                if norm_id:
                    ch_map[norm_id] = ch

    wanted_raw: set[str] | None = None
    wanted_norm: set[str] | None = None
    if args.chapters:
        items = [c.strip() for c in args.chapters.split(",") if c.strip()]
        wanted_raw = set(items)
        wanted_norm = {normalize_chapter_id(c) for c in items if normalize_chapter_id(c)}

    non_vad_types = {t.strip().lower() for t in args.no_vad_types.split(",") if t.strip()}
    trap_re = build_trap_regex(glossary_p if glossary_p.exists() else None)
    haas_keywords = "" if (not use_haas or args.no_haas_keywords) else build_haas_keywords(glossary_p if glossary_p.exists() else None)
    use_batched = not args.no_batched
    filter_applause = not args.no_applause_filter

    if use_haas:
        kw_cnt = len(haas_keywords.splitlines()) if haas_keywords else 0
        hyb_tag = f"hybrid=on(dur>={args.hybrid_min_dur:.1f}s,cps<{args.hybrid_min_cps:.2f},db>={args.hybrid_speech_db:.1f})" if args.hybrid_whisper_fallback else "hybrid=off"
        print(
            f"[local-mc] Engine: Haas-ja-v1.0 Q8_0 (speech.cpp {args.haas_device}, "
            f"<= {args.haas_max_span:.1f}s slices, 2-pass kw={kw_cnt}, {hyb_tag})",
            flush=True,
        )

    to_run: list[dict[str, Any]] = []
    for m in mc_segments:
        mid = str(m["mc_id"])
        cid = str(m.get("chapter_id", mid))
        if wanted_raw is not None:
            cand_keys = {mid, cid, normalize_chapter_id(mid), normalize_chapter_id(cid)}
            if not (cand_keys & (wanted_raw | (wanted_norm or set()))):
                continue
        if args.skip_existing and (out_dir / f"{mid}_whisper_mc.json").exists():
            print(f"[local-mc] Skip existing {mid}", flush=True)
            continue
        to_run.append(m)

    t_all = time.perf_counter()
    model = None
    batched_pipe = None
    pool: concurrent.futures.ProcessPoolExecutor | None = None
    hybrid_factory = _make_lazy_hybrid_whisper_factory(cpu_threads=args.cpu_threads) if (use_haas and args.hybrid_whisper_fallback) else None
    flagged = 0
    review_path = out_dir / "mc_review_list.txt"

    try:
        for m in to_run:
            mid = str(m["mc_id"])
            abs0_opt = meta_abs_start_opt(m, ch_map=ch_map)
            if abs0_opt is None:
                print(
                    f"[local-mc] WARNING: '{mid}' missing abs_start_sec in manifest; defaulting to 0.0s.",
                    file=sys.stderr,
                    flush=True,
                )
                abs0 = 0.0
            else:
                abs0 = abs0_opt

            track_type = str(m.get("track_type") or m.get("type") or "mc").lower()
            use_vad = bool(m["use_vad"]) if "use_vad" in m else (track_type not in non_vad_types)
            wav_path = _resolve_mc_wav_path(proj, m, mid)

            info = sf.info(str(wav_path))
            dur = float(info.duration)
            t0 = time.perf_counter()
            skipped_applause = 0

            if use_haas:
                orig_segs, added, dur, skipped_applause, used_dev = transcribe_chapter_haas(
                    wav_path,
                    proj_dir=proj,
                    use_vad=use_vad,
                    do_gap=(not args.skip_gap_recovery),
                    filter_applause=filter_applause,
                    keywords=haas_keywords,
                    device=args.haas_device,
                    cpu_threads=args.cpu_threads,
                    max_span_sec=args.haas_max_span,
                    mc_id=mid,
                    hybrid_whisper_fallback=args.hybrid_whisper_fallback,
                    hybrid_min_dur=args.hybrid_min_dur,
                    hybrid_min_cps=args.hybrid_min_cps,
                    hybrid_speech_db=args.hybrid_speech_db,
                    hybrid_model_factory=hybrid_factory,
                )
                model_label = f"haas-ja-v1.0-q8_0-{used_dev.lower()}-2pass" if haas_keywords else f"haas-ja-v1.0-q8_0-{used_dev.lower()}"
                mode_tag = f"HAAS-VAD({used_dev})" if use_vad else f"HAAS-ENERGY({used_dev})"
            elif use_vad and args.workers > 1 and dur > args.chunk_threshold_sec:
                y, sr = load_mono_16k(wav_path, allow_resample=True)
                dur = len(y) / float(sr)
                chunks = split_long_mc_chunks(y, sr, target_chunk_sec=args.chunk_target_sec)
                if pool is None:
                    pool = concurrent.futures.ProcessPoolExecutor(
                        max_workers=args.workers,
                        initializer=_init_chunk_worker,
                        initargs=(str(proj), args.cpu_threads, use_batched),
                    )
                print(
                    f"[local-mc] {mid} ({dur:.1f}s, {track_type}): {len(chunks)} chunks x {args.workers} workers ({args.cpu_threads}T, batched={use_batched})",
                    flush=True,
                )
                jobs = [
                    (
                        str(wav_path),
                        c0,
                        c1,
                        dur,
                        c_idx == len(chunks) - 1,
                        True,
                        not args.skip_gap_recovery,
                        args.batch_size,
                        filter_applause,
                    )
                    for c_idx, (c0, c1) in enumerate(chunks)
                ]
                orig_segs = []
                added_raw: list[dict[str, Any]] = []
                for o_part, a_part, sk_ap in pool.map(_run_chunk_job, jobs):
                    for s in o_part:
                        if not _has_major_overlap(s, orig_segs):
                            orig_segs.append(s)
                    added_raw.extend(a_part)
                    skipped_applause += sk_ap
                added = []
                for s in added_raw:
                    if not _has_major_overlap(s, orig_segs) and not _has_major_overlap(s, added):
                        added.append(s)
                model_label = "faster-whisper-large-v3-turbo-int8-cpu"
                mode_tag = "BATCH-VAD" if use_batched else "VAD"
            else:
                if model is None:
                    from faster_whisper import BatchedInferencePipeline, WhisperModel

                    t_load = time.perf_counter()
                    v63_on = activate_silero_v63()
                    model = WhisperModel(
                        "large-v3-turbo",
                        device="cpu",
                        compute_type="int8",
                        cpu_threads=args.cpu_threads,
                        num_workers=1,
                        local_files_only=True,
                    )
                    batched_pipe = BatchedInferencePipeline(model=model) if use_batched else None
                    vad_tag = "silero-v6.3" if v63_on else "silero-v6.0"
                    print(
                        f"[local-mc] Loaded large-v3-turbo INT8 ({args.cpu_threads}T, batched={use_batched}, vad={vad_tag}) "
                        f"in {time.perf_counter() - t_load:.2f}s",
                        flush=True,
                    )
                orig_segs, added, dur, skipped_applause = transcribe_chapter_single(
                    model,
                    batched_pipe if use_vad else None,
                    wav_path,
                    use_vad=use_vad,
                    do_gap=(not args.skip_gap_recovery),
                    batch_size=args.batch_size,
                    filter_applause=filter_applause,
                )
                model_label = "faster-whisper-large-v3-turbo-int8-cpu"
                mode_tag = ("BATCH-VAD" if use_batched else "VAD") if use_vad else "NON-VAD-ENERGY"

            merged = sorted(orig_segs + added, key=lambda x: (x["start"], x["end"]))
            for idx, s in enumerate(merged):
                s["id"] = idx
            hybrid_cnt = sum(1 for s in merged if s.get("engine_fallback") == "whisper_hybrid")

            res = {
                "model": model_label,
                "is_mc": True,
                "mc_id": mid,
                "chapter_id": m.get("chapter_id", mid),
                "track_type": track_type,
                "use_vad": use_vad,
                "batched": bool(not use_haas and use_vad and use_batched),
                "audio": str(wav_path),
                "offset_in_chapter_sec": m.get("offset_in_chapter_sec", 0.0),
                "abs_start_sec": abs0,
                "duration": round(dur, 3),
                "infer_sec": round(time.perf_counter() - t0, 2),
                "vad_gap_recovery_added": len(added),
                "skipped_applause_gaps": skipped_applause,
                "hybrid_whisper_segs": hybrid_cnt,
                "segments": merged,
            }
            out_json = out_dir / f"{mid}_whisper_mc.json"
            atomic_write_json(out_json, res)
            hyb_info = f", hybrid={hybrid_cnt}" if hybrid_cnt else ""
            print(
                f"[local-mc] {mid} ({track_type}/{mode_tag}): {len(orig_segs)} -> {len(merged)} segs "
                f"(+{len(added)} gap, -{skipped_applause} applause{hyb_info}) in {res['infer_sec']}s ({dur / max(0.1, res['infer_sec']):.2f}x RT)",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        try:
            flagged, review_path = rebuild_merged_outputs(
                mc_segments,
                out_dir,
                trap_re,
                glossary_loaded=glossary_p.exists(),
            )
        except Exception as exc:
            print(f"[local-mc] WARNING: rebuild_merged_outputs failed during cleanup: {exc}", file=sys.stderr, flush=True)

    print(f"[local-mc] DONE in {time.perf_counter() - t_all:.1f}s | merged flagged={flagged} -> {review_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
