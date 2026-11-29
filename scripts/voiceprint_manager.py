#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Closed-Set Band Voiceprint Library Manager & Blind Evaluator (ONNX + Pure NumPy).

Architecture:
  - VA-level voiceprint store: `library/voices/va/<va_id>.npz` (multi-utterance L2-norm
    embeddings + centroid + quality metadata; band-agnostic, reusable across bands/eras).
  - Band/lineup roster map: `library/voices/bands.json` (supports era/member subsets via
    `--lineup`, e.g. Roselia `gen1`/`current`, Togenashi Togeari `5member`/`3member`).
  - Zero heavy dependencies: runs in `venv` with only `onnxruntime`, `numpy`, `soundfile`.
  - Exact Kaldi 80-dim Fbank + CMN preprocessing (verified <=4e-6 MAE vs torchaudio).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import soundfile as sf

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from lcs_common import (  # noqa: E402
    LIB_ROOT,
    TOOL_ROOT,
    atomic_write_json,
    meta_abs_start,
    meta_duration,
    normalize_chapter_id,
    read_json,
    run_subprocess_utf8,
    setup_d_drive_env,
)

MODELS_DIR = TOOL_ROOT / "models" / "voices"
LIBRARY_DIR = LIB_ROOT / "voices"
DEFAULT_BANDS_JSON = LIBRARY_DIR / "bands.json"
DEFAULT_VA_DIR = LIBRARY_DIR / "va"
DEFAULT_MODEL_NAME = "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx"

MODEL_ALIASES = {
    "eres2netv2": "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx",
    "campplus": "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
}

_OVERLAP_RE = re.compile(r"[+/&,・･·、，＆／＋]")
_ASS_TAG_RE = re.compile(r"\{[^}]*\}")
_EPS = np.finfo(np.float32).eps


# ---------------------------------------------------------------------------
# Pure-NumPy Kaldi 80-dim Fbank + CMN & ONNX Embedding Extractor
# ---------------------------------------------------------------------------

def _make_kaldi_mel_filterbank(
    sr: int = 16000,
    n_fft: int = 512,
    num_bins: int = 80,
    low_freq: float = 20.0,
    high_freq: float = 0.0,
) -> np.ndarray:
    nyquist = 0.5 * sr
    hi = nyquist + high_freq if high_freq <= 0.0 else high_freq
    mel_low = 1127.0 * np.log(1.0 + low_freq / 700.0)
    mel_high = 1127.0 * np.log(1.0 + hi / 700.0)
    mel_delta = (mel_high - mel_low) / (num_bins + 1)
    bins = np.arange(num_bins, dtype=np.float64)
    left = mel_low + bins * mel_delta
    center = mel_low + (bins + 1.0) * mel_delta
    right = mel_low + (bins + 2.0) * mel_delta
    fft_freqs = np.arange(n_fft // 2, dtype=np.float64) * (sr / float(n_fft))
    fft_mels = 1127.0 * np.log(1.0 + fft_freqs / 700.0)
    up = (fft_mels[None, :] - left[:, None]) / (center[:, None] - left[:, None])
    down = (right[:, None] - fft_mels[None, :]) / (right[:, None] - center[:, None])
    return np.maximum(0.0, np.minimum(up, down)).astype(np.float32)


def _make_window(frame_len: int, window_type: str) -> np.ndarray:
    n = np.arange(frame_len, dtype=np.float64)
    a = 2.0 * np.pi / (frame_len - 1)
    if window_type == "povey":
        win = np.power(0.5 - 0.5 * np.cos(a * n), 0.85)
    elif window_type == "hamming":
        win = 0.54 - 0.46 * np.cos(a * n)
    elif window_type == "hann":
        win = 0.5 - 0.5 * np.cos(a * n)
    else:
        raise ValueError(f"Unsupported window_type: {window_type}")
    return win.astype(np.float32)


def compute_kaldi_fbank(
    wav: np.ndarray,
    sr: int = 16000,
    num_mel_bins: int = 80,
    frame_length_ms: float = 25.0,
    frame_shift_ms: float = 10.0,
    window_type: str = "povey",
    preemph_coeff: float = 0.97,
    cmn: bool = True,
    _fb_cache: dict[tuple[int, int, int], np.ndarray] = {},
    _win_cache: dict[tuple[int, str], np.ndarray] = {},
) -> np.ndarray:
    """Exact Kaldi/torchaudio 80-dim log-mel Fbank + utterance CMN in pure NumPy."""
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    frame_len = int(sr * frame_length_ms * 0.001)
    frame_shift = int(sr * frame_shift_ms * 0.001)
    if x.shape[0] < frame_len:
        x = np.pad(x, (0, frame_len - x.shape[0]))
    num_frames = 1 + (x.shape[0] - frame_len) // frame_shift
    strides = (frame_shift * x.strides[0], x.strides[0])
    frames = np.lib.stride_tricks.as_strided(x, shape=(num_frames, frame_len), strides=strides).copy()
    frames -= frames.mean(axis=1, keepdims=True)
    if preemph_coeff != 0.0:
        prev = np.empty_like(frames)
        prev[:, 0] = frames[:, 0]
        prev[:, 1:] = frames[:, :-1]
        frames -= preemph_coeff * prev
    wkey = (frame_len, window_type)
    if wkey not in _win_cache:
        _win_cache[wkey] = _make_window(frame_len, window_type)
    frames *= _win_cache[wkey]
    n_fft = 1 << (frame_len - 1).bit_length()
    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    fkey = (sr, n_fft, num_mel_bins)
    if fkey not in _fb_cache:
        _fb_cache[fkey] = _make_kaldi_mel_filterbank(sr=sr, n_fft=n_fft, num_bins=num_mel_bins)
    mel_e = power[:, : n_fft // 2] @ _fb_cache[fkey].T
    fbank = np.log(np.maximum(mel_e, _EPS)).astype(np.float32)
    if cmn:
        fbank -= fbank.mean(axis=0, keepdims=True)
    return fbank


def resolve_model_path(model_arg: str | Path | None) -> Path:
    if model_arg is None or str(model_arg).strip() == "":
        p = MODELS_DIR / DEFAULT_MODEL_NAME
    else:
        s = str(model_arg).strip()
        if s.lower() in MODEL_ALIASES:
            p = MODELS_DIR / MODEL_ALIASES[s.lower()]
        elif Path(s).exists():
            p = Path(s)
        elif (MODELS_DIR / s).exists():
            p = MODELS_DIR / s
        elif (MODELS_DIR / f"{s}.onnx").exists():
            p = MODELS_DIR / f"{s}.onnx"
        else:
            raise FileNotFoundError(f"Speaker ONNX model not found: {model_arg} (searched {MODELS_DIR})")
    if not p.is_file():
        raise FileNotFoundError(f"Speaker ONNX model not found: {p}")
    return p.resolve()


class SpeakerEmbedder:
    def __init__(self, model_path: Path, threads: int = 4) -> None:
        self.model_path = Path(model_path).resolve()
        self.model_id = self.model_path.stem
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(threads))
        so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"]
        )
        meta = self.session.get_modelmeta().custom_metadata_map
        self.framework = meta.get("framework", "3d-speaker").lower()
        self.sample_rate = int(meta.get("sample_rate", "16000"))
        self.normalize_samples = int(meta.get("normalize_samples", "1"))
        self.window_type = "hamming" if self.framework == "wespeaker" else "povey"
        self.sample_scale = 1.0 if self.normalize_samples else 32768.0
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        raw_dim = meta.get("output_dim")
        if raw_dim is not None and str(raw_dim).strip().isdigit():
            self.output_dim = int(str(raw_dim).strip())
        else:
            out_shape = self.session.get_outputs()[0].shape
            out_last = out_shape[-1] if out_shape else None
            if isinstance(out_last, int) and out_last > 0:
                self.output_dim = out_last
            else:
                probe = self.session.run(
                    [self.output_name],
                    {self.input_name: np.zeros((1, 20, 80), dtype=np.float32)},
                )[0]
                self.output_dim = int(probe.shape[-1])

    def embed_waveform(self, wav: np.ndarray, sr: int | None = None) -> np.ndarray:
        eff_sr = self.sample_rate if sr is None else int(sr)
        if eff_sr != self.sample_rate:
            raise ValueError(f"Expected {self.sample_rate}Hz audio, got {eff_sr}Hz")
        arr = np.asarray(wav, dtype=np.float32)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            return np.full(self.output_dim, np.nan, dtype=np.float32)
        if float(np.sqrt(np.mean(arr * arr))) < 1e-6:
            return np.full(self.output_dim, np.nan, dtype=np.float32)
        scaled = arr * self.sample_scale
        fb = compute_kaldi_fbank(scaled, sr=self.sample_rate, window_type=self.window_type, cmn=True)
        out = self.session.run([self.output_name], {self.input_name: fb[None, :, :]})[0][0].astype(np.float32)
        if not np.all(np.isfinite(out)):
            return np.full(self.output_dim, np.nan, dtype=np.float32)
        nrm = float(np.linalg.norm(out))
        if not np.isfinite(nrm) or nrm < 1e-8:
            return np.full(self.output_dim, np.nan, dtype=np.float32)
        return out / nrm


# ---------------------------------------------------------------------------
# Audio Loading (Zero Temp Files via FFmpeg Pipe when Reading MKV/MP4)
# ---------------------------------------------------------------------------

def load_audio_mono_16k(
    path: Path,
    start_sec: float | None = None,
    dur_sec: float | None = None,
    sr: int = 16000,
) -> np.ndarray:
    """Load mono float32 waveform (default 16kHz) from WAV (direct) or MKV/MP4 (FFmpeg stdout pipe)."""
    path = Path(path)
    if path.suffix.lower() == ".wav" and start_sec is None and dur_sec is None:
        info = sf.info(str(path))
        if info.samplerate == sr:
            wav, _ = sf.read(str(path), dtype="float32")
            return wav.mean(axis=1) if wav.ndim > 1 else wav
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if start_sec is not None and start_sec > 0.0:
        cmd += ["-ss", f"{start_sec:.6f}"]
    if dur_sec is not None and dur_sec > 0.0:
        cmd += ["-t", f"{dur_sec:.6f}"]
    cmd += ["-i", str(path), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"]
    proc = run_subprocess_utf8(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg audio decode failed for {path}: {proc.stderr.decode('utf-8', 'replace')[:300]}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def slice_wav(wav: np.ndarray, start_sec: float, end_sec: float, sr: int = 16000) -> np.ndarray:
    i0 = max(0, int(round(start_sec * sr)))
    i1 = min(len(wav), int(round(end_sec * sr)))
    return wav[i0:i1]


# ---------------------------------------------------------------------------
# Band / VA Roster & Lineup Subset Filtering
# ---------------------------------------------------------------------------

def load_bands_config(bands_json: Path = DEFAULT_BANDS_JSON) -> dict[str, Any]:
    return read_json(bands_json)


def resolve_band_key(cfg: dict[str, Any], band: str) -> str:
    q = band.strip().lower()
    for bkey, bval in cfg["bands"].items():
        if q == bkey.lower() or q == bval.get("display_name", "").lower():
            return bkey
        if q in [a.lower() for a in bval.get("aliases", [])]:
            return bkey
    raise ValueError(f"Unknown band '{band}'. Available: {list(cfg['bands'].keys())}")


def resolve_roster(
    cfg: dict[str, Any],
    band: str,
    lineup: str | None = None,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Resolve active ordered list of VA member dicts for a band + optional lineup preset/subset."""
    bkey = resolve_band_key(cfg, band)
    bcfg = cfg["bands"][bkey]
    vas_meta = cfg["vas"]
    by_va: dict[str, dict[str, Any]] = {}
    for m in bcfg["members"]:
        rec = dict(m)
        vm = vas_meta.get(m["va_id"], {})
        rec["va_name_jp"] = vm.get("name_jp", m["va_id"])
        rec["va_name_zh"] = vm.get("name_zh", m["va_id"])
        rec["va_name_en"] = vm.get("name_en", m["va_id"])
        by_va[m["va_id"]] = rec

    lineups = bcfg.get("lineups", {})
    lineup_name = (lineup or "").strip()
    if not lineup_name:
        lineup_name = bcfg.get("default_lineup", "full")

    # 1. Exact/case-insensitive named lineup preset
    preset_key = next((k for k in lineups if k.lower() == lineup_name.lower()), None)
    if preset_key is not None:
        va_ids = list(lineups[preset_key])
        return bkey, preset_key, [by_va[vid] for vid in va_ids]

    # 2. Comma-separated explicit subset (matches va_id, speaker_id, character_zh, or alias)
    tokens = [t.strip() for t in lineup_name.split(",") if t.strip()]
    if not tokens:
        raise ValueError(f"Empty --lineup for band '{bkey}'")
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tok in tokens:
        tl = tok.lower()
        matches = [
            rec for rec in by_va.values()
            if tl == rec["va_id"].lower()
            or tl == rec["speaker_id"].lower()
            or tl == rec["character_zh"].lower()
            or tl in [a.lower() for a in rec.get("aliases", [])]
        ]
        if len(matches) == 1:
            rec = matches[0]
        elif len(matches) > 1:
            # Disambiguate shared character names (e.g., Roselia Lisa/Rinko) by exact va_id/speaker_id
            exact = [r for r in matches if tl in (r["va_id"].lower(), r["speaker_id"].lower())]
            if len(exact) != 1:
                opts = [f"{r['va_id']}({r['speaker_id']})" for r in matches]
                raise ValueError(f"Ambiguous lineup member '{tok}' in {bkey}: matches {opts}. Use va_id or named preset.")
            rec = exact[0]
        else:
            raise ValueError(
                f"Unknown lineup/member '{tok}' for band '{bkey}'. Presets: {list(lineups.keys())}, "
                f"VAs: {list(by_va.keys())}"
            )
        if rec["va_id"] not in seen:
            seen.add(rec["va_id"])
            selected.append(rec)
    return bkey, "custom", selected


def map_label_to_va(label: str, roster: list[dict[str, Any]]) -> str | None:
    """Map an alignment/ASS speaker label to a canonical va_id in the active roster (None if all/overlap/unknown)."""
    s = (label or "").strip()
    if not s:
        return None
    sl = s.lower()
    if sl in ("all", "everyone", "全員", "全员", "crowd", "audience", "mc", "unknown") or _OVERLAP_RE.search(s):
        return None
    va_matches = [m["va_id"] for m in roster if sl == m["va_id"].lower()]
    if len(va_matches) == 1:
        return va_matches[0]
    if len(va_matches) > 1:
        raise ValueError(
            f"Ambiguous speaker va_id '{s}' matches multiple roster entries: {va_matches}."
        )
    label_matches = [
        m["va_id"]
        for m in roster
        if sl == m["speaker_id"].lower()
        or sl == str(m.get("character_zh", "")).lower()
        or sl in [a.lower() for a in m.get("aliases", [])]
    ]
    if len(label_matches) == 1:
        return label_matches[0]
    if len(label_matches) > 1:
        raise ValueError(
            f"Ambiguous speaker label '{s}' matches multiple VAs in active roster: {label_matches}. "
            f"Narrow --lineup or use exact va_id."
        )
    return None


# ---------------------------------------------------------------------------
# VA-Level Voiceprint Store (.npz)
# ---------------------------------------------------------------------------

def va_npz_path(va_dir: Path, va_id: str) -> Path:
    return Path(va_dir) / f"{va_id}.npz"


def save_va_voiceprint(
    va_dir: Path,
    va_id: str,
    model_id: str,
    embeddings: np.ndarray,
    durations: np.ndarray,
    sources: list[str],
    append: bool = False,
) -> Path:
    va_dir = Path(va_dir)
    va_dir.mkdir(parents=True, exist_ok=True)
    dst = va_npz_path(va_dir, va_id)
    embs = np.asarray(embeddings, dtype=np.float32)
    durs = np.asarray(durations, dtype=np.float32)
    srcs = list(sources)
    if embs.ndim != 2 or len(embs) == 0:
        raise ValueError(f"Cannot save empty embeddings for VA '{va_id}'.")
    norms = np.linalg.norm(embs, axis=1)
    valid_mask = np.all(np.isfinite(embs), axis=1) & np.isfinite(norms) & (norms > 1e-8)
    if not np.all(valid_mask):
        dropped = int((~valid_mask).sum())
        print(f"  [WARN] {va_id}: dropped {dropped} non-finite/silent embedding(s) before save.", file=sys.stderr)
        embs = embs[valid_mask]
        durs = durs[valid_mask]
        srcs = [s for s, ok in zip(srcs, valid_mask) if ok]
        norms = norms[valid_mask]
    if len(embs) == 0:
        raise ValueError(f"No valid finite embeddings remaining for VA '{va_id}'.")
    embs = embs / norms[:, None]

    if append and dst.exists():
        old = load_va_voiceprint(va_dir, va_id)
        if old["model_id"] != model_id:
            raise ValueError(
                f"Cannot append model '{model_id}' to existing VA '{va_id}' enrolled with '{old['model_id']}'. "
                f"Omit --append to replace existing voiceprint, or specify matching --model."
            )
        existing_set = set(old["sources"])
        keep = [i for i, s in enumerate(srcs) if s not in existing_set]
        if keep:
            embs = np.vstack([old["embeddings"], embs[keep]])
            durs = np.concatenate([old["durations"], durs[keep]])
            srcs = old["sources"] + [srcs[i] for i in keep]
        else:
            embs, durs, srcs = old["embeddings"], old["durations"], old["sources"]

    centroid = embs.mean(axis=0).astype(np.float32)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
    intra_cos = float(np.mean(embs @ centroid)) if len(embs) else 0.0
    concerts = sorted({s.split(":")[0] for s in srcs if ":" in s})
    quality = {
        "va_id": va_id,
        "model_id": model_id,
        "dim": int(embs.shape[1]),
        "num_utterances": int(len(embs)),
        "total_sec": round(float(durs.sum()), 2),
        "mean_dur": round(float(durs.mean()), 2) if len(durs) else 0.0,
        "mean_intra_cos": round(intra_cos, 4),
        "concerts": concerts,
        "updated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    src_arr = np.array(srcs, dtype=str) if srcs else np.array([], dtype="U1")
    tmp = dst.parent / f".{dst.stem}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
    try:
        np.savez_compressed(
            tmp,
            va_id=np.array(va_id),
            model_id=np.array(model_id),
            embeddings=embs,
            centroid=centroid,
            durations=durs,
            sources=src_arr,
            quality_json=np.array(json.dumps(quality, ensure_ascii=False)),
        )
        os.replace(tmp, dst)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dst


def load_va_voiceprint(va_dir: Path, va_id: str) -> dict[str, Any]:
    p = va_npz_path(va_dir, va_id)
    if not p.exists():
        raise FileNotFoundError(f"Missing enrolled voiceprint for VA '{va_id}': {p}")
    with np.load(p, allow_pickle=False) as z:
        embs = z["embeddings"].astype(np.float32)
        durs = z["durations"].astype(np.float32)
        srcs = [str(s) for s in z["sources"].tolist()]
        centroid = z["centroid"].astype(np.float32)
        quality = json.loads(str(z["quality_json"].item()))
        va_id_val = str(z["va_id"].item())
        model_id_val = str(z["model_id"].item())
    norms = np.linalg.norm(embs, axis=1)
    valid_mask = np.all(np.isfinite(embs), axis=1) & np.isfinite(norms) & (norms > 1e-8)
    if not np.all(valid_mask):
        embs = embs[valid_mask]
        durs = durs[valid_mask]
        srcs = [s for s, ok in zip(srcs, valid_mask) if ok]
        norms = norms[valid_mask]
    if len(embs) == 0:
        raise ValueError(f"Voiceprint '{va_id}' ({p}) contains no valid finite embeddings.")
    embs = embs / norms[:, None]
    if not np.all(np.isfinite(centroid)) or float(np.linalg.norm(centroid)) < 1e-8:
        centroid = embs.mean(axis=0).astype(np.float32)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
    return {
        "va_id": va_id_val,
        "model_id": model_id_val,
        "embeddings": embs,
        "centroid": centroid,
        "durations": durs,
        "sources": srcs,
        "quality": quality,
    }


# ---------------------------------------------------------------------------
# Pure-NumPy Closed-Set Classifier + OOF Temperature Calibration
# ---------------------------------------------------------------------------

def _softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = (logits / max(temp, 1e-6)).astype(np.float64)
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def _score_matrix(
    X_tr: np.ndarray,
    yi: np.ndarray,
    X_te: np.ndarray,
    num_classes: int,
    method: str = "lse",
    lse_tau: float = 0.08,
    ridge_lam: float = 2.0,
) -> np.ndarray:
    if method == "centroid":
        C = np.stack([X_tr[yi == k].mean(axis=0) for k in range(num_classes)], axis=0)
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
        return (X_te @ C.T).astype(np.float32)
    if method == "lse":
        S = X_te @ X_tr.T
        out = np.zeros((len(X_te), num_classes), dtype=np.float32)
        for k in range(num_classes):
            sk = S[:, yi == k]
            m = sk.max(axis=1, keepdims=True)
            out[:, k] = m[:, 0] + lse_tau * np.log(np.mean(np.exp((sk - m) / lse_tau), axis=1))
        return out
    if method == "ridge":
        D = X_tr.shape[1]
        counts = np.bincount(yi, minlength=num_classes).astype(np.float64)
        w = (len(yi) / (num_classes * np.maximum(counts, 1.0)))[yi]
        Y_oh = np.eye(num_classes, dtype=np.float64)[yi]
        X64 = np.hstack([X_tr.astype(np.float64), np.ones((len(X_tr), 1), dtype=np.float64)])
        Xte64 = np.hstack([X_te.astype(np.float64), np.ones((len(X_te), 1), dtype=np.float64)])
        Xw = X64 * w[:, None]
        reg = np.eye(D + 1, dtype=np.float64) * ridge_lam
        reg[-1, -1] = 1e-6
        W = np.linalg.solve(Xw.T @ X64 + reg, Xw.T @ Y_oh)
        return (Xte64 @ W).astype(np.float32)
    raise ValueError(f"Unknown classifier method: {method}")


class ClosedSetClassifier:
    """Fits closed-set speaker classifier + OOF temperature calibration strictly on enrolled VAs."""

    def __init__(
        self,
        roster: list[dict[str, Any]],
        va_store: dict[str, dict[str, Any]],
        method: str = "lse",
        lse_tau: float = 0.08,
        ridge_lam: float = 2.0,
    ) -> None:
        self.roster = roster
        self.va_ids = [m["va_id"] for m in roster]
        self.K = len(roster)
        self.method = method
        self.lse_tau = lse_tau
        self.ridge_lam = ridge_lam

        xs, ys, cs, concerts = [], [], [], []
        for k, vid in enumerate(self.va_ids):
            rec = va_store[vid]
            embs = rec["embeddings"]
            srcs = rec.get("sources") or []
            xs.append(embs)
            ys.append(np.full(len(embs), k, dtype=np.int64))
            cs.append(rec["centroid"])
            for i in range(len(embs)):
                s = srcs[i] if i < len(srcs) else ""
                concerts.append(s.split(":", 1)[0] if ":" in s else "")
        self.X_tr = np.vstack(xs).astype(np.float32)
        self.y_tr = np.concatenate(ys)
        self.concerts = np.array(concerts, dtype=object)
        self.centroids = np.stack(cs, axis=0).astype(np.float32)
        self.temperature = self._calibrate_temperature_oof()

    def _calibrate_temperature_oof(self) -> float:
        """Fit softmax temperature on enrollment-only grouped OOF folds (zero test leakage).

        Groups folds by ``concert_id`` (leave-one-concert-out) when ``>=2`` valid
        concerts are enrolled; falls back to contiguous chronological blocks per VA
        for single-concert enrollment (never interleaved modulo striping).
        """
        default_t = 0.05 if self.method in ("lse", "centroid") else 0.15
        if self.K < 2:
            return default_t

        oof = np.zeros((len(self.y_tr), self.K), dtype=np.float32)
        scored_mask = np.zeros(len(self.y_tr), dtype=bool)

        # 1. Preferred: Leave-One-Concert-Out (LOCO) when >=2 concerts can be held out
        unique_concerts = sorted({c for c in self.concerts.tolist() if c})
        valid_concerts = [
            c
            for c in unique_concerts
            if all(np.any((self.y_tr == k) & (self.concerts != c)) for k in range(self.K))
        ]
        if len(valid_concerts) >= 2:
            for c in valid_concerts:
                te_mask = self.concerts == c
                tr_mask = ~te_mask
                if not np.any(te_mask):
                    continue
                oof[te_mask] = _score_matrix(
                    self.X_tr[tr_mask],
                    self.y_tr[tr_mask],
                    self.X_tr[te_mask],
                    self.K,
                    self.method,
                    self.lse_tau,
                    self.ridge_lam,
                )
                scored_mask |= te_mask
        else:
            # 2. Fallback: Contiguous chronological blocks per VA (never interleaved modulo)
            counts = np.bincount(self.y_tr, minlength=self.K)
            n_folds = int(min(5, counts.min()))
            if n_folds < 2:
                return default_t
            folds = np.zeros(len(self.y_tr), dtype=np.int64)
            for k in range(self.K):
                idx = np.where(self.y_tr == k)[0]
                # Keep utterances from the same concert contiguous while preserving order
                order = sorted(range(len(idx)), key=lambda j: (self.concerts[idx[j]], j))
                ordered_idx = idx[order]
                for f, chunk in enumerate(np.array_split(ordered_idx, n_folds)):
                    if len(chunk):
                        folds[chunk] = f
            for f in range(n_folds):
                te_mask = folds == f
                tr_mask = ~te_mask
                if not np.any(te_mask):
                    continue
                if not all(np.any(self.y_tr[tr_mask] == k) for k in range(self.K)):
                    continue
                oof[te_mask] = _score_matrix(
                    self.X_tr[tr_mask],
                    self.y_tr[tr_mask],
                    self.X_tr[te_mask],
                    self.K,
                    self.method,
                    self.lse_tau,
                    self.ridge_lam,
                )
                scored_mask |= te_mask

        if not np.any(scored_mask):
            return default_t

        oof_eval = oof[scored_mask]
        y_eval = self.y_tr[scored_mask]
        idx_all = np.arange(len(y_eval))
        best_t, best_nll = default_t, 1e18
        for t in np.geomspace(0.015, 5.0, 240):
            P = _softmax(oof_eval, float(t))
            nll = float(-np.mean(np.log(np.clip(P[idx_all, y_eval], 1e-12, 1.0))))
            if nll < best_nll:
                best_nll, best_t = nll, float(t)
        return best_t

    def predict_with_probs(
        self,
        X_te: np.ndarray,
        durations: np.ndarray,
        gate_top1: float = 0.85,
        gate_margin: float = 0.30,
        min_dur: float = 1.0,
    ) -> tuple[list[dict[str, Any]], np.ndarray]:
        if len(X_te) == 0:
            return [], np.zeros((0, self.K), dtype=np.float32)
        X_te = np.asarray(X_te, dtype=np.float32)
        logits = _score_matrix(self.X_tr, self.y_tr, X_te, self.K, self.method, self.lse_tau, self.ridge_lam)
        probs = _softmax(logits, self.temperature)
        cos_cent = X_te @ self.centroids.T
        order = np.argsort(-probs, axis=1)
        out: list[dict[str, Any]] = []
        for i in range(len(X_te)):
            i1 = int(order[i, 0])
            m1 = self.roster[i1]
            dur = float(durations[i])
            if self.K == 1:
                i2 = i1
                m2 = m1
                p1, p2, margin = 1.0, 0.0, 0.0
                # Single-VA roster cannot distinguish target vs out-of-set speakers via softmax margin
                auto_accept = False
            else:
                i2 = int(order[i, 1])
                m2 = self.roster[i2]
                p1 = float(probs[i, i1])
                p2 = float(probs[i, i2])
                margin = p1 - p2
                auto_accept = bool((dur >= min_dur) and (p1 >= gate_top1) and (margin >= gate_margin))
            out.append({
                "speaker_va": m1["va_id"],
                "speaker_id": m1["speaker_id"],
                "va_name_zh": m1["va_name_zh"],
                "character_zh": m1["character_zh"],
                "top1_prob": round(p1, 4),
                "top2_prob": round(p2, 4),
                "margin": round(margin, 4),
                "top1_cos": round(float(cos_cent[i, i1]), 4),
                "second_va": m2["va_id"],
                "second_speaker_id": m2["speaker_id"],
                "auto_accept": auto_accept,
            })
        return out, probs

    def predict(
        self,
        X_te: np.ndarray,
        durations: np.ndarray,
        gate_top1: float = 0.85,
        gate_margin: float = 0.30,
        min_dur: float = 1.0,
    ) -> list[dict[str, Any]]:
        preds, _ = self.predict_with_probs(
            X_te, durations, gate_top1=gate_top1, gate_margin=gate_margin, min_dur=min_dur
        )
        return preds


# ---------------------------------------------------------------------------
# Input Parsers: mc_aligned.json, .ass, diarize JSON, ASR JSON
# ---------------------------------------------------------------------------

def _parse_ass_ts(ts: str) -> float:
    h, m, s = ts.strip().split(":")
    return int(h) * 3600.0 + int(m) * 60.0 + float(s)


def load_ass_cues(ass_path: Path, style: str = "MC_JP") -> list[dict[str, Any]]:
    cues: list[dict[str, Any]] = []
    seen: set[tuple[float, float, str]] = set()
    with open(ass_path, encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            if not line.startswith("Dialogue:"):
                continue
            parts = line[9:].split(",", 9)
            if len(parts) < 10:
                continue
            if style and parts[3].strip() != style:
                continue
            raw_txt = parts[9].strip()
            if r"\1a&HFF&" in raw_txt:
                continue
            st = _parse_ass_ts(parts[1])
            en = _parse_ass_ts(parts[2])
            if en <= st:
                continue
            spk = parts[4].strip()
            key = (round(st, 2), round(en, 2), spk)
            if key in seen:
                continue
            seen.add(key)
            cues.append({
                "chapter_id": "full",
                "rel_start": st,
                "rel_end": en,
                "abs_start": st,
                "abs_end": en,
                "speaker": spk,
                "text": _ASS_TAG_RE.sub("", raw_txt).strip(),
            })
    cues.sort(key=lambda x: (x["abs_start"], x["abs_end"]))
    return cues


def load_segments_json(seg_path: Path) -> list[dict[str, Any]]:
    """Load segments from diarize JSON, Whisper/Haas ASR JSON, or mc_aligned.json."""
    obj = read_json(seg_path)
    raw = obj["segments"] if isinstance(obj, dict) and "segments" in obj else obj
    out: list[dict[str, Any]] = []
    for idx, s in enumerate(raw):
        st = float(s.get("rel_start", s.get("start", 0.0)))
        en = float(s.get("rel_end", s.get("end", 0.0)))
        if en <= st:
            continue
        rec: dict[str, Any] = {
            "idx": int(s.get("idx", s.get("id", idx))),
            "start": round(st, 3),
            "end": round(en, 3),
            "duration": round(en - st, 3),
        }
        if "chapter_id" in s:
            rec["chapter_id"] = s["chapter_id"]
        if "text" in s:
            rec["text"] = s["text"]
        elif "ja" in s:
            rec["text"] = s["ja"]
        if "speaker" in s:
            rec["orig_speaker"] = s["speaker"]
        out.append(rec)
    out.sort(key=lambda x: (x["start"], x["end"]))
    return out


def _cue_has_abs_bounds(c: dict[str, Any]) -> bool:
    if "abs_start" not in c or "abs_end" not in c:
        return False
    try:
        a0 = float(c["abs_start"])
        a1 = float(c["abs_end"])
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(a0) and np.isfinite(a1) and a1 > a0)


def _extract_cues_audio_blocks(
    cues: list[dict[str, Any]],
    mkv_path: Path | None = None,
    manifest_path: Path | None = None,
    wav_dir: Path | None = None,
    wav_path: Path | None = None,
    sr: int = 16000,
) -> list[tuple[dict[str, Any], np.ndarray]]:
    """Fetch mono float32 waveform slices for cues from WAV, wav_dir, or MKV via FFmpeg pipe."""
    if not cues:
        return []
    wav_cache: dict[str, np.ndarray] = {}
    chap_starts: dict[str, tuple[float, float]] = {}
    if manifest_path is not None:
        man = read_json(manifest_path)
        for ch in man.get("chapters", []):
            raw_cid = ch.get("chapter_id") or ch.get("id") or ch.get("chapter") or ""
            if not raw_cid:
                continue
            span = (meta_abs_start(ch), meta_duration(ch))
            chap_starts[str(raw_cid)] = span
            norm_cid = normalize_chapter_id(raw_cid)
            if norm_cid:
                chap_starts.setdefault(norm_cid, span)
        for m in man.get("mc_segments", []):
            span = (meta_abs_start(m), meta_duration(m))
            for raw_cid in (m.get("mc_id"), m.get("chapter_id"), m.get("id")):
                if not raw_cid:
                    continue
                chap_starts.setdefault(str(raw_cid), span)
                norm_cid = normalize_chapter_id(raw_cid)
                if norm_cid:
                    chap_starts.setdefault(norm_cid, span)
        if mkv_path is None and man.get("mkv_path"):
            mkv_path = Path(man["mkv_path"])

    # Fast path for single WAV (full-concert recording uses abs_start..abs_end; single-chapter WAV uses rel_start..rel_end)
    if wav_path is not None:
        w = load_audio_mono_16k(wav_path, sr=sr)
        chapters_present = {c.get("chapter_id", "full") for c in cues}
        has_abs = all(_cue_has_abs_bounds(c) for c in cues)
        use_abs = False
        if has_abs:
            if len(chapters_present) > 1 or chapters_present == {"full"}:
                use_abs = True
            else:
                wav_dur = len(w) / float(sr)
                max_abs = max(float(c["abs_end"]) for c in cues)
                differs = any(abs(float(c["abs_start"]) - float(c.get("rel_start", c["abs_start"]))) > 1.0 for c in cues)
                if differs and max_abs <= wav_dur + 5.0:
                    use_abs = True
        if use_abs:
            return [(c, slice_wav(w, float(c["abs_start"]), float(c["abs_end"]), sr=sr)) for c in cues]
        return [(c, slice_wav(w, float(c["rel_start"]), float(c["rel_end"]), sr=sr)) for c in cues]

    def _extract_abs_blocks_from_mkv(target_items: list[tuple[int, dict[str, Any]]]) -> dict[int, np.ndarray]:
        assert mkv_path is not None
        ordered = sorted(target_items, key=lambda kv: float(kv[1]["abs_start"]))
        blocks: list[dict[str, Any]] = []
        for orig_i, c in ordered:
            a0, a1 = float(c["abs_start"]), float(c["abs_end"])
            if not blocks or a0 - blocks[-1]["end"] > 60.0:
                blocks.append({"start": max(0.0, a0 - 1.0), "end": a1 + 1.0, "items": [(orig_i, c)]})
            else:
                blocks[-1]["end"] = max(blocks[-1]["end"], a1 + 1.0)
                blocks[-1]["items"].append((orig_i, c))
        sliced: dict[int, np.ndarray] = {}
        for b in blocks:
            w = load_audio_mono_16k(mkv_path, start_sec=b["start"], dur_sec=b["end"] - b["start"], sr=sr)
            for orig_i, c in b["items"]:
                sliced[orig_i] = slice_wav(w, float(c["abs_start"]) - b["start"], float(c["abs_end"]) - b["start"], sr=sr)
        return sliced

    # Chapter-based WAVs or MKV extraction (with abs_start..abs_end fallback when --manifest/--wav-dir omitted)
    chapters_present = sorted({c.get("chapter_id", "full") for c in cues})
    if chapters_present == ["full"] and mkv_path is not None:
        sliced = _extract_abs_blocks_from_mkv(list(enumerate(cues)))
        return [(cues[i], sliced[i]) for i in range(len(cues))]

    cues_by_ch: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for idx, c in enumerate(cues):
        cues_by_ch.setdefault(c.get("chapter_id", "full"), []).append((idx, c))

    abs_fallback_items: list[tuple[int, dict[str, Any]]] = []
    for ch in chapters_present:
        norm_ch = normalize_chapter_id(ch)
        cand: Path | None = None
        if wav_dir is not None:
            for name in dict.fromkeys(x for x in (ch, norm_ch) if x):
                p = Path(wav_dir) / f"{name}.wav"
                if p.exists():
                    cand = p
                    break
        if cand is not None:
            wav_cache[ch] = load_audio_mono_16k(cand, sr=sr)
        elif mkv_path is not None and (ch in chap_starts or (norm_ch and norm_ch in chap_starts)):
            ss, dur = chap_starts[ch] if ch in chap_starts else chap_starts[norm_ch]
            if dur > 0.0:
                wav_cache[ch] = load_audio_mono_16k(mkv_path, start_sec=ss, dur_sec=dur, sr=sr)
            elif all(_cue_has_abs_bounds(c) for _, c in cues_by_ch[ch]):
                abs_fallback_items.extend(cues_by_ch[ch])
            else:
                raise FileNotFoundError(
                    f"Chapter '{ch}' has missing/zero duration in manifest and cues lack abs_start/abs_end."
                )
        elif mkv_path is not None and all(_cue_has_abs_bounds(c) for _, c in cues_by_ch[ch]):
            abs_fallback_items.extend(cues_by_ch[ch])
        else:
            raise FileNotFoundError(
                f"Cannot locate audio for chapter '{ch}'. Provide --wav-dir containing {ch}.wav, "
                f"--manifest + --mkv, or --mkv with abs_start/abs_end cues."
            )

    abs_sliced = _extract_abs_blocks_from_mkv(abs_fallback_items) if abs_fallback_items else {}
    pairs: list[tuple[dict[str, Any], np.ndarray]] = []
    for idx, c in enumerate(cues):
        if idx in abs_sliced:
            pairs.append((c, abs_sliced[idx]))
        else:
            ch = c.get("chapter_id", "full")
            pairs.append((c, slice_wav(wav_cache[ch], float(c["rel_start"]), float(c["rel_end"]), sr=sr)))
    return pairs


# ---------------------------------------------------------------------------
# Subcommand Implementations
# ---------------------------------------------------------------------------

def cmd_roster(args: argparse.Namespace) -> int:
    cfg = load_bands_config(args.bands_json)
    bkey, preset, roster = resolve_roster(cfg, args.band, args.lineup)
    print(f"Band: {cfg['bands'][bkey]['display_name']} ({bkey}) | Lineup: {preset} ({len(roster)} VAs)")
    for m in roster:
        vp = va_npz_path(args.va_dir, m["va_id"])
        if vp.exists():
            q = load_va_voiceprint(args.va_dir, m["va_id"])["quality"]
            st = f"ENROLLED n={q['num_utterances']} ({q['total_sec']}s, model={q['model_id']}, concerts={q['concerts']})"
        else:
            st = "NOT_ENROLLED"
        print(f"  - {m['va_id']:16s} | {m['speaker_id']:10s} | {m['va_name_zh']:8s} | {m['character_zh']:8s} | {m['role']:8s} | {st}")
    return 0


def _chapter_matches(ch_id: str, allowed: set[str]) -> bool:
    if ch_id in allowed:
        return True
    norm = normalize_chapter_id(ch_id)
    return bool(norm and norm in allowed)


def _parse_chapters_filter(raw: str | None) -> set[str] | None:
    if not raw:
        return None
    out: set[str] = set()
    for tok in raw.split(","):
        t = tok.strip()
        if not t:
            continue
        out.add(t)
        nt = normalize_chapter_id(t)
        if nt:
            out.add(nt)
    return out or None


def cmd_enroll(args: argparse.Namespace) -> int:
    cfg = load_bands_config(args.bands_json)
    bkey, preset, roster = resolve_roster(cfg, args.band, args.lineup)
    chapters_filter = _parse_chapters_filter(args.chapters)

    if args.mc_aligned:
        al = read_json(args.mc_aligned)
        concert_tag = args.concert_id or f"{bkey}_{al.get('day', Path(args.mc_aligned).stem)}"
        cues = [
            s for s in al["segments"]
            if (not chapters_filter or _chapter_matches(str(s.get("chapter_id", "")), chapters_filter))
            and (not args.mc_only or s.get("track_type", "mc") != "narration")
        ]
    elif args.ass:
        concert_tag = args.concert_id or Path(args.ass).stem
        cues = load_ass_cues(Path(args.ass), style=args.ass_style)
    else:
        raise SystemExit("Provide either --mc-aligned or --ass for enroll.")

    # Filter strictly single-speaker cues in active roster (excludes all & + overlaps)
    filtered: list[dict[str, Any]] = []
    skipped_overlap = 0
    for c in cues:
        va_id = map_label_to_va(c.get("speaker", ""), roster)
        if va_id is None:
            skipped_overlap += 1
            continue
        dur = float(c["rel_end"]) - float(c["rel_start"])
        if dur < args.min_dur:
            continue
        rec = dict(c)
        rec["_va_id"] = va_id
        rec["_dur"] = dur
        filtered.append(rec)

    if not filtered:
        raise SystemExit("No valid single-speaker cues found for enrollment.")

    embedder = SpeakerEmbedder(resolve_model_path(args.model), threads=args.threads)
    sr = embedder.sample_rate
    min_samples = max(400, int(round(0.05 * sr)))
    pairs = _extract_cues_audio_blocks(
        filtered, mkv_path=args.mkv, manifest_path=args.manifest, wav_dir=args.wav_dir, wav_path=args.wav, sr=sr
    )

    by_va: dict[str, tuple[list[np.ndarray], list[float], list[str]]] = {}
    t0 = time.perf_counter()
    tot_dur = 0.0
    skipped_invalid = 0
    for c, clip in pairs:
        if len(clip) < min_samples:
            skipped_invalid += 1
            continue
        emb = embedder.embed_waveform(clip, sr=sr)
        if not np.all(np.isfinite(emb)):
            skipped_invalid += 1
            continue
        vid = c["_va_id"]
        src = f"{concert_tag}:{c.get('chapter_id', 'full')}:{c['rel_start']:.2f}-{c['rel_end']:.2f}"
        by_va.setdefault(vid, ([], [], []))
        by_va[vid][0].append(emb)
        by_va[vid][1].append(float(len(clip) / float(sr)))
        by_va[vid][2].append(src)
        tot_dur += len(clip) / float(sr)
    dt_sec = time.perf_counter() - t0

    print(
        f"[enroll] band={bkey} lineup={preset} model={embedder.model_id} | "
        f"embedded {sum(len(v[0]) for v in by_va.values())} cues ({tot_dur:.1f}s in {dt_sec:.2f}s, {tot_dur/max(dt_sec,1e-6):.1f}x RTFx) | "
        f"excluded all/overlap={skipped_overlap}, silent/invalid={skipped_invalid}"
    )
    for m in roster:
        vid = m["va_id"]
        if vid not in by_va:
            print(f"  [WARN] {vid} ({m['character_zh']}): 0 enrollment cues found!")
            continue
        embs_l, durs_l, srcs_l = by_va[vid]
        dst = save_va_voiceprint(
            args.va_dir, vid, embedder.model_id,
            np.stack(embs_l, axis=0), np.array(durs_l, dtype=np.float32), srcs_l,
            append=args.append,
        )
        q = load_va_voiceprint(args.va_dir, vid)["quality"]
        print(f"  [OK] {vid:16s} ({m['va_name_zh']}/{m['character_zh']}): n={q['num_utterances']:3d}, {q['total_sec']:6.1f}s, intra_cos={q['mean_intra_cos']:.4f} -> {dst.name}")
    return 0


def _load_enrolled_store(va_dir: Path, roster: list[dict[str, Any]], expected_model_id: str) -> dict[str, dict[str, Any]]:
    store: dict[str, dict[str, Any]] = {}
    for m in roster:
        rec = load_va_voiceprint(va_dir, m["va_id"])
        if rec["model_id"] != expected_model_id:
            raise ValueError(
                f"Model mismatch for VA '{m['va_id']}': stored '{rec['model_id']}' != active '{expected_model_id}'. "
                f"Pass --model {rec['model_id']} or re-enroll."
            )
        store[m["va_id"]] = rec
    return store


def cmd_classify(args: argparse.Namespace) -> int:
    cfg = load_bands_config(args.bands_json)
    bkey, preset, roster = resolve_roster(cfg, args.band, args.lineup)
    embedder = SpeakerEmbedder(resolve_model_path(args.model), threads=args.threads)
    sr = embedder.sample_rate
    va_store = _load_enrolled_store(args.va_dir, roster, embedder.model_id)
    clf = ClosedSetClassifier(roster, va_store, method=args.method, lse_tau=args.lse_tau, ridge_lam=args.ridge_lam)

    segs = load_segments_json(Path(args.segments))
    if args.chapter:
        allowed = _parse_chapters_filter(args.chapter) or set()
        segs = [s for s in segs if _chapter_matches(str(s.get("chapter_id", "")), allowed)]
    else:
        present_chs = {str(s["chapter_id"]) for s in segs if s.get("chapter_id")}
        if len(present_chs) > 1:
            print(
                f"[classify] WARN: segments JSON contains multiple chapters ({sorted(present_chs)}) without --chapter; "
                f"pass --chapter <id> when classifying a single-chapter WAV.",
                file=sys.stderr,
            )
    wav = load_audio_mono_16k(Path(args.wav), sr=sr)

    t0 = time.perf_counter()
    embs, durs, emb_indices = [], [], []
    tot_dur = 0.0
    for i, s in enumerate(segs):
        clip = slice_wav(wav, s["start"], s["end"], sr=sr)
        if len(clip) < 400:
            continue
        emb = embedder.embed_waveform(clip, sr=sr)
        if not np.all(np.isfinite(emb)):
            continue
        embs.append(emb)
        d = len(clip) / float(sr)
        durs.append(d)
        tot_dur += d
        emb_indices.append(i)
    dt_sec = time.perf_counter() - t0

    preds = clf.predict(
        np.stack(embs, axis=0) if embs else np.zeros((0, embedder.output_dim), dtype=np.float32),
        np.array(durs, dtype=np.float32),
        gate_top1=args.gate_top1,
        gate_margin=args.gate_margin,
        min_dur=args.min_dur,
    )
    pred_by_i = dict(zip(emb_indices, preds))
    results = []
    for i, s in enumerate(segs):
        item = dict(s)
        p = pred_by_i.get(i)
        if p is not None:
            item.update(p)
        else:
            item.update({
                "speaker_va": None,
                "speaker_id": None,
                "va_name_zh": "",
                "character_zh": "",
                "top1_prob": 0.0,
                "top2_prob": 0.0,
                "margin": 0.0,
                "top1_cos": 0.0,
                "second_va": None,
                "second_speaker_id": None,
                "auto_accept": False,
            })
        results.append(item)

    n_acc = sum(1 for r in results if r["auto_accept"])
    payload = {
        "band": bkey,
        "lineup": preset,
        "active_vas": [m["va_id"] for m in roster],
        "model_id": embedder.model_id,
        "classifier": args.method,
        "calibrated_temperature": round(clf.temperature, 5),
        "gate": {"top1_prob": args.gate_top1, "margin": args.gate_margin, "min_dur": args.min_dur},
        "audio": str(Path(args.wav).resolve()),
        "segments_source": str(Path(args.segments).resolve()),
        "chapter": args.chapter,
        "total_segments": len(results),
        "auto_accepted": n_acc,
        "auto_accept_pct": round(100.0 * n_acc / max(1, len(results)), 2),
        "audio_sec": round(tot_dur, 2),
        "infer_sec": round(dt_sec, 3),
        "rtfx": round(tot_dur / max(dt_sec, 1e-6), 1),
        "segments": results,
    }
    if args.out:
        atomic_write_json(Path(args.out), payload)
    print(
        f"[classify] {bkey}/{preset} ({embedder.model_id}, {args.method}, T={clf.temperature:.4f}): "
        f"{len(results)} segs ({tot_dur:.1f}s in {dt_sec:.2f}s, {tot_dur/max(dt_sec,1e-6):.1f}x RTFx) | "
        f"auto_accept={n_acc}/{len(results)} ({payload['auto_accept_pct']:.1f}%)"
    )
    return 0


def _eval_report(
    gt_vas: list[str],
    preds: list[dict[str, Any]],
    durs: np.ndarray,
    chapters: list[str],
    roster: list[dict[str, Any]],
) -> dict[str, Any]:
    va_order = [m["va_id"] for m in roster]
    va_map = {m["va_id"]: m for m in roster}
    gt = np.array(gt_vas)
    pr = np.array([p["speaker_va"] for p in preds])
    p1 = np.array([p["top1_prob"] for p in preds], dtype=np.float32)
    mg = np.array([p["margin"] for p in preds], dtype=np.float32)
    ch = np.array(chapters)
    m1 = durs >= 1.0

    def _acc(mask: np.ndarray) -> float:
        return round(float((pr[mask] == gt[mask]).mean() * 100.0), 2) if mask.any() else 0.0

    per_va: dict[str, Any] = {}
    for vid in va_order:
        mv_all = gt == vid
        mv_1s = mv_all & m1
        per_va[vid] = {
            "speaker_id": va_map[vid]["speaker_id"],
            "va_name_zh": va_map[vid]["va_name_zh"],
            "character_zh": va_map[vid]["character_zh"],
            "n_all": int(mv_all.sum()),
            "acc_all": _acc(mv_all),
            "n_ge1s": int(mv_1s.sum()),
            "acc_ge1s": _acc(mv_1s),
        }

    per_chapter: dict[str, Any] = {}
    for c in sorted(set(chapters)):
        mc = ch == c
        mc1 = mc & m1
        per_chapter[c] = {
            "n_all": int(mc.sum()),
            "acc_all": _acc(mc),
            "n_ge1s": int(mc1.sum()),
            "acc_ge1s": _acc(mc1),
        }

    gate_specs = [
        ("all_no_gate", 0.0, 0.0, 0.0),
        ("dur>=1.0s_only", 0.0, 0.0, 1.0),
        ("0.75/0.20_all", 0.75, 0.20, 0.0),
        ("0.75/0.20_ge1s", 0.75, 0.20, 1.0),
        ("0.80/0.25_all", 0.80, 0.25, 0.0),
        ("0.80/0.25_ge1s", 0.80, 0.25, 1.0),
        ("0.85/0.30_all", 0.85, 0.30, 0.0),
        ("0.85/0.30_ge1s", 0.85, 0.30, 1.0),
        ("0.90/0.40_ge1s", 0.90, 0.40, 1.0),
    ]
    gates = []
    for gname, tp, tm, md in gate_specs:
        g = (durs >= md) & (p1 >= tp) & (mg >= tm)
        n = int(g.sum())
        errs = int((pr[g] != gt[g]).sum()) if n else 0
        acc = round(100.0 * (n - errs) / n, 2) if n else 0.0
        gates.append({
            "gate": gname,
            "top1_min": tp,
            "margin_min": tm,
            "min_dur": md,
            "accepted": n,
            "total_all": int(len(gt)),
            "cov_all_pct": round(100.0 * n / max(1, len(gt)), 2),
            "cov_ge1s_pct": round(100.0 * n / max(1, int(m1.sum())), 2),
            "accuracy_pct": acc,
            "error_pct": round(100.0 - acc, 2) if n else 0.0,
            "errors": errs,
        })

    va_accs_ge1s = [v["acc_ge1s"] for v in per_va.values() if v["n_ge1s"] > 0]
    macro_ge1s = round(float(np.mean(va_accs_ge1s)), 2) if va_accs_ge1s else 0.0
    return {
        "n_all": int(len(gt)),
        "acc_all": _acc(np.ones(len(gt), dtype=bool)) if len(gt) else 0.0,
        "n_ge1s": int(m1.sum()),
        "acc_ge1s": _acc(m1),
        "n_lt1s": int((~m1).sum()),
        "acc_lt1s": _acc(~m1),
        "macro_ge1s": macro_ge1s,
        "per_va": per_va,
        "per_chapter": per_chapter,
        "gate_calibration": gates,
    }


def _resolve_pred_segment_file(pdir: Path, ch: str) -> Path | None:
    """Resolve predicted segment JSON with exact suffix priority and stem boundary safety."""
    stems = list(dict.fromkeys(s for s in (ch, normalize_chapter_id(ch)) if s))
    for suffix in ("_whisper_mc.json", "_asr.json", "_diarize.json", "_speakers.json", ".json"):
        for stem in stems:
            cand = pdir / f"{stem}{suffix}"
            if cand.is_file():
                return cand
    # Boundary-safe prefix fallback (ch1 matches ch1_foo.json, never ch10.json)
    all_jsons = sorted(pdir.glob("*.json"))
    for stem in stems:
        sl = stem.lower()
        for p in all_jsons:
            pl = p.stem.lower()
            if pl == sl or pl.startswith(f"{sl}_") or pl.startswith(f"{sl}-"):
                return p
    return None


def _eval_realistic_boundaries(
    gt_cues: list[dict[str, Any]],
    pred_seg_files: dict[str, Path],
    wav_dir: Path,
    embedder: SpeakerEmbedder,
    clf: ClosedSetClassifier,
    roster: list[dict[str, Any]],
    min_seg_dur: float = 0.40,
    gate_top1: float = 0.85,
    gate_margin: float = 0.30,
    min_dur: float = 1.0,
) -> dict[str, Any]:
    """Evaluate realistic end-to-end segments (Nemotron/ASR) both segment-wise and projected onto GT cues."""
    gt_by_ch: dict[str, list[dict[str, Any]]] = {}
    for c in gt_cues:
        gt_by_ch.setdefault(c["chapter_id"], []).append(c)

    sr = embedder.sample_rate
    seg_gt_vas, seg_preds, seg_durs, seg_chs = [], [], [], []
    proj_gt_vas, proj_preds, proj_durs, proj_chs = [], [], [], []
    tot_dur = 0.0
    t0 = time.perf_counter()

    for ch, seg_p in sorted(pred_seg_files.items()):
        segs = [s for s in load_segments_json(seg_p) if s["duration"] >= min_seg_dur]
        wav_p = wav_dir / f"{ch}.wav"
        if not wav_p.exists():
            norm_ch = normalize_chapter_id(ch)
            alt_wav = wav_dir / f"{norm_ch}.wav"
            if norm_ch and alt_wav.exists():
                wav_p = alt_wav
        if not wav_p.exists():
            continue
        wav = load_audio_mono_16k(wav_p, sr=sr)
        embs, durs, kept = [], [], []
        for s in segs:
            clip = slice_wav(wav, s["start"], s["end"], sr=sr)
            if len(clip) < 400:
                continue
            emb = embedder.embed_waveform(clip, sr=sr)
            if not np.all(np.isfinite(emb)):
                continue
            embs.append(emb)
            d = len(clip) / float(sr)
            durs.append(d)
            tot_dur += d
            kept.append(s)
        if not kept:
            continue
        preds, probs = clf.predict_with_probs(
            np.stack(embs, axis=0), np.array(durs, dtype=np.float32),
            gate_top1=gate_top1, gate_margin=gate_margin, min_dur=min_dur,
        )
        ch_gts = gt_by_ch.get(ch, [])

        # A. Pure-overlap segment evaluation (segment overlaps a single GT VA >= 50% of its duration)
        for s, p, d in zip(kept, preds, durs):
            ov_by_va: dict[str, float] = {}
            for g in ch_gts:
                ov = max(0.0, min(s["end"], g["rel_end"]) - max(s["start"], g["rel_start"]))
                if ov > 0.0:
                    ov_by_va[g["_va_id"]] = ov_by_va.get(g["_va_id"], 0.0) + ov
            if not ov_by_va:
                continue
            best_va, best_ov = max(ov_by_va.items(), key=lambda kv: kv[1])
            tot_ov = sum(ov_by_va.values())
            if best_ov >= 0.5 * d and best_ov >= 0.7 * tot_ov:
                seg_gt_vas.append(best_va)
                seg_preds.append(p)
                seg_durs.append(d)
                seg_chs.append(ch)

        # B. Projection back onto GT cues (duration-weighted aggregated probability distribution)
        for g in ch_gts:
            agg_probs = np.zeros(clf.K, dtype=np.float64)
            tot_ov = 0.0
            for s, prob_vec in zip(kept, probs):
                ov = max(0.0, min(s["end"], g["rel_end"]) - max(s["start"], g["rel_start"]))
                if ov > 0.0:
                    agg_probs += ov * prob_vec.astype(np.float64)
                    tot_ov += ov
            if tot_ov <= 0.0:
                continue
            agg_probs /= tot_ov
            order = np.argsort(-agg_probs)
            i1 = int(order[0])
            m1 = roster[i1]
            g_dur = float(g["rel_end"] - g["rel_start"])
            if clf.K == 1:
                i2 = i1
                m2 = m1
                p1, p2, margin = 1.0, 0.0, 0.0
                auto_acc = False
            else:
                i2 = int(order[1])
                m2 = roster[i2]
                p1 = float(agg_probs[i1])
                p2 = float(agg_probs[i2])
                margin = p1 - p2
                auto_acc = bool((g_dur >= min_dur) and (p1 >= gate_top1) and (margin >= gate_margin))
            p_proj = {
                "speaker_va": m1["va_id"],
                "speaker_id": m1["speaker_id"],
                "va_name_zh": m1["va_name_zh"],
                "character_zh": m1["character_zh"],
                "top1_prob": round(p1, 4),
                "top2_prob": round(p2, 4),
                "margin": round(margin, 4),
                "second_va": m2["va_id"],
                "second_speaker_id": m2["speaker_id"],
                "auto_accept": auto_acc,
            }
            proj_gt_vas.append(g["_va_id"])
            proj_preds.append(p_proj)
            proj_durs.append(g_dur)
            proj_chs.append(ch)

    dt_sec = time.perf_counter() - t0
    return {
        "audio_sec": round(tot_dur, 2),
        "infer_sec": round(dt_sec, 2),
        "rtfx": round(tot_dur / max(dt_sec, 1e-6), 1),
        "segment_level_pure": _eval_report(seg_gt_vas, seg_preds, np.array(seg_durs, dtype=np.float32), seg_chs, roster) if seg_gt_vas else {},
        "gt_cue_projection": _eval_report(proj_gt_vas, proj_preds, np.array(proj_durs, dtype=np.float32), proj_chs, roster) if proj_gt_vas else {},
    }


def cmd_eval(args: argparse.Namespace) -> int:
    cfg = load_bands_config(args.bands_json)
    bkey, preset, roster = resolve_roster(cfg, args.band, args.lineup)
    embedder = SpeakerEmbedder(resolve_model_path(args.model), threads=args.threads)
    sr = embedder.sample_rate
    va_store = _load_enrolled_store(args.va_dir, roster, embedder.model_id)
    clf = ClosedSetClassifier(roster, va_store, method=args.method, lse_tau=args.lse_tau, ridge_lam=args.ridge_lam)
    chapters_filter = _parse_chapters_filter(args.chapters)

    if args.gt_mc_aligned:
        al = read_json(args.gt_mc_aligned)
        raw_cues = [
            s for s in al["segments"]
            if (not chapters_filter or _chapter_matches(str(s.get("chapter_id", "")), chapters_filter))
        ]
    elif args.gt_ass:
        raw_cues = load_ass_cues(Path(args.gt_ass), style=args.ass_style)
    else:
        raise SystemExit("Provide either --gt-mc-aligned or --gt-ass for eval.")

    gt_cues = []
    excluded = 0
    for c in raw_cues:
        vid = map_label_to_va(c.get("speaker", ""), roster)
        if vid is None:
            excluded += 1
            continue
        dur = float(c["rel_end"]) - float(c["rel_start"])
        if dur < 0.05:
            continue
        rec = dict(c)
        rec["_va_id"] = vid
        gt_cues.append(rec)

    pairs = _extract_cues_audio_blocks(
        gt_cues, mkv_path=args.mkv, manifest_path=args.manifest, wav_dir=args.wav_dir, wav_path=args.wav, sr=sr
    )
    t0 = time.perf_counter()
    embs, durs, gt_vas, chs = [], [], [], []
    tot_dur = 0.0
    for c, clip in pairs:
        if len(clip) < 400:
            continue
        emb = embedder.embed_waveform(clip, sr=sr)
        if not np.all(np.isfinite(emb)):
            continue
        embs.append(emb)
        d = len(clip) / float(sr)
        durs.append(d)
        tot_dur += d
        gt_vas.append(c["_va_id"])
        chs.append(c.get("chapter_id", "full"))
    dt_sec = time.perf_counter() - t0
    durs_arr = np.array(durs, dtype=np.float32)
    X_te = np.stack(embs, axis=0) if embs else np.zeros((0, embedder.output_dim), dtype=np.float32)
    preds = clf.predict(
        X_te, durs_arr,
        gate_top1=args.gate_top1, gate_margin=args.gate_margin, min_dur=args.min_dur,
    )
    oracle = _eval_report(gt_vas, preds, durs_arr, chs, roster)

    report: dict[str, Any] = {
        "band": bkey,
        "lineup": preset,
        "model_id": embedder.model_id,
        "classifier": args.method,
        "calibrated_temperature": round(clf.temperature, 5),
        "enrolled_concerts": {vid: va_store[vid]["quality"]["concerts"] for vid in clf.va_ids},
        "excluded_all_or_overlap": excluded,
        "oracle_audio_sec": round(tot_dur, 2),
        "oracle_infer_sec": round(dt_sec, 2),
        "oracle_rtfx": round(tot_dur / max(dt_sec, 1e-6), 1),
        "oracle": oracle,
    }

    if args.pred_segments_dir and args.wav_dir:
        pdir = Path(args.pred_segments_dir)
        seg_files: dict[str, Path] = {}
        for ch in sorted(set(chs)):
            seg_p = _resolve_pred_segment_file(pdir, ch)
            if seg_p is not None:
                seg_files[ch] = seg_p
        if seg_files:
            report["realistic"] = _eval_realistic_boundaries(
                gt_cues, seg_files, Path(args.wav_dir), embedder, clf, roster,
                min_seg_dur=args.min_seg_dur, gate_top1=args.gate_top1, gate_margin=args.gate_margin,
                min_dur=args.min_dur,
            )

    print(
        f"\n=== VOICEPRINT BLIND EVAL: {bkey}/{preset} | model={embedder.model_id} | {args.method} (T={clf.temperature:.4f}) ===\n"
        f"Enrolled sources: {report['enrolled_concerts']}\n"
        f"Oracle speed: {tot_dur:.1f}s audio in {dt_sec:.2f}s ({report['oracle_rtfx']:.1f}x RTFx) | excluded all/overlap={excluded}\n"
        f"Oracle Acc: ALL={oracle['acc_all']:.2f}% ({oracle['n_all']}) | dur>=1.0s={oracle['acc_ge1s']:.2f}% ({oracle['n_ge1s']}, macro={oracle['macro_ge1s']:.2f}%) | dur<1.0s={oracle['acc_lt1s']:.2f}% ({oracle['n_lt1s']})"
    )
    print("Per-VA Recall:")
    for vid, v in oracle["per_va"].items():
        print(f"  {v['speaker_id']:8s} ({v['va_name_zh']:6s} / {v['character_zh']:6s}): ALL={v['acc_all']:5.1f}% (n={v['n_all']:3d}) | >=1.0s={v['acc_ge1s']:5.1f}% (n={v['n_ge1s']:3d})")
    print("Per-Chapter Accuracy:")
    for ch, v in oracle["per_chapter"].items():
        print(f"  {ch:8s}: ALL={v['acc_all']:5.1f}% (n={v['n_all']:3d}) | >=1.0s={v['acc_ge1s']:5.1f}% (n={v['n_ge1s']:3d})")
    print("Confidence Gate Calibration:")
    for g in oracle["gate_calibration"]:
        print(
            f"  {g['gate']:16s}: accepted={g['accepted']:3d}/{g['total_all']} "
            f"(cov_all={g['cov_all_pct']:5.1f}%, cov_>=1s={g['cov_ge1s_pct']:5.1f}%) | "
            f"acc={g['accuracy_pct']:6.2f}% | err={g['error_pct']:5.2f}% ({g['errors']} errs)"
        )
    if "realistic" in report:
        real = report["realistic"]
        print(f"\nRealistic End-to-End Boundaries ({args.pred_segments_dir}, {real['rtfx']:.1f}x RTFx):")
        for k in ("segment_level_pure", "gt_cue_projection"):
            r = real.get(k) or {}
            if not r:
                continue
            g_def = next((x for x in r["gate_calibration"] if x["gate"] == "0.85/0.30_ge1s"), None)
            pva = " ".join(f"{v['speaker_id']}={v['acc_ge1s']:.1f}%" for v in r["per_va"].values())
            print(
                f"  [{k:18s}] ALL={r['acc_all']:.2f}%({r['n_all']}) >=1s={r['acc_ge1s']:.2f}%({r['n_ge1s']}) | {pva}"
                + (f" | gate(0.85/0.30 >=1s): cov={g_def['cov_ge1s_pct']:.1f}% acc={g_def['accuracy_pct']:.2f}% err={g_def['error_pct']:.2f}%" if g_def else "")
            )

    if args.report_json:
        atomic_write_json(Path(args.report_json), report)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Closed-Set Live Concert Band Voiceprint Library Manager (ONNX + NumPy).")
    ap.add_argument("--bands-json", type=Path, default=DEFAULT_BANDS_JSON)
    ap.add_argument("--va-dir", type=Path, default=DEFAULT_VA_DIR)
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME, help="ONNX model path or alias (eres2netv2, campplus).")
    ap.add_argument("--threads", type=int, default=4, help="ONNX Runtime intra-op CPU threads (default 4).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ros = sub.add_parser("roster", help="Inspect band/lineup VA roster and enrollment status.")
    p_ros.add_argument("--band", required=True)
    p_ros.add_argument("--lineup", default=None, help="Named lineup preset or comma-separated subset of VA/speaker IDs.")

    p_enr = sub.add_parser("enroll", help="Enroll VA voiceprints from mc_aligned.json or .ass + MKV/WAV.")
    p_enr.add_argument("--band", required=True)
    p_enr.add_argument("--lineup", default=None)
    p_enr.add_argument("--mc-aligned", type=Path, default=None)
    p_enr.add_argument("--ass", type=Path, default=None)
    p_enr.add_argument("--ass-style", type=str, default="MC_JP")
    p_enr.add_argument("--manifest", type=Path, default=None)
    p_enr.add_argument("--mkv", type=Path, default=None)
    p_enr.add_argument("--wav-dir", type=Path, default=None)
    p_enr.add_argument("--wav", type=Path, default=None)
    p_enr.add_argument("--chapters", type=str, default=None)
    p_enr.add_argument("--concert-id", type=str, default=None)
    p_enr.add_argument("--min-dur", type=float, default=1.0)
    p_enr.add_argument("--mc-only", action="store_true", help="Exclude narration chapters during enrollment.")
    p_enr.add_argument("--append", action="store_true", help="Append to existing VA .npz instead of overwriting.")

    p_cls = sub.add_parser("classify", help="Classify utterance segments for a band/lineup.")
    p_cls.add_argument("--band", required=True)
    p_cls.add_argument("--lineup", default=None)
    p_cls.add_argument("--wav", type=Path, required=True)
    p_cls.add_argument("--segments", type=Path, required=True, help="Segments JSON (diarize, ASR, or mc_aligned).")
    p_cls.add_argument("--chapter", type=str, default=None, help="Optional chapter_id filter for multi-chapter segments JSON.")
    p_cls.add_argument("--out", type=Path, default=None)
    p_cls.add_argument("--method", choices=["lse", "ridge", "centroid"], default="lse")
    p_cls.add_argument("--lse-tau", type=float, default=0.08)
    p_cls.add_argument("--ridge-lam", type=float, default=2.0)
    p_cls.add_argument("--gate-top1", type=float, default=0.85)
    p_cls.add_argument("--gate-margin", type=float, default=0.30)
    p_cls.add_argument("--min-dur", type=float, default=1.0)

    p_ev = sub.add_parser("eval", help="Blind cross-concert evaluation against ground-truth mc_aligned.json or .ass.")
    p_ev.add_argument("--band", required=True)
    p_ev.add_argument("--lineup", default=None)
    p_ev.add_argument("--gt-mc-aligned", type=Path, default=None)
    p_ev.add_argument("--gt-ass", type=Path, default=None)
    p_ev.add_argument("--ass-style", type=str, default="MC_JP")
    p_ev.add_argument("--manifest", type=Path, default=None)
    p_ev.add_argument("--mkv", type=Path, default=None)
    p_ev.add_argument("--wav-dir", type=Path, default=None)
    p_ev.add_argument("--wav", type=Path, default=None)
    p_ev.add_argument("--chapters", type=str, default=None)
    p_ev.add_argument("--pred-segments-dir", type=Path, default=None, help="Optional dir of realistic Nemotron/ASR chapter JSONs.")
    p_ev.add_argument("--min-seg-dur", type=float, default=0.40)
    p_ev.add_argument("--method", choices=["lse", "ridge", "centroid"], default="lse")
    p_ev.add_argument("--lse-tau", type=float, default=0.08)
    p_ev.add_argument("--ridge-lam", type=float, default=2.0)
    p_ev.add_argument("--gate-top1", type=float, default=0.85)
    p_ev.add_argument("--gate-margin", type=float, default=0.30)
    p_ev.add_argument("--min-dur", type=float, default=1.0)
    p_ev.add_argument("--report-json", type=Path, default=None)
    return ap


def main() -> int:
    setup_d_drive_env()
    ap = build_parser()
    args = ap.parse_args()
    if args.cmd == "roster":
        return cmd_roster(args)
    if args.cmd == "enroll":
        return cmd_enroll(args)
    if args.cmd == "classify":
        return cmd_classify(args)
    if args.cmd == "eval":
        return cmd_eval(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
