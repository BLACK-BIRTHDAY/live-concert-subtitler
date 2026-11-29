#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Parameterized Vocal Separation on AMD Radeon 780M (Native Windows ROCm 10.2 / DirectML).

Runs inside `<TOOL_ROOT>\venv_rocm` (`torch+rocm`, `gfx1103`)
with MIOpen compiled kernel cache pinned to `<TOOL_ROOT>\cache\miopen`:
  - `--tier fast` (default, routine 90% tracks): `MDX23C-8KFFT-InstVoc_HQ.ckpt` (`overlap=1`, FP16 autocast),
    measured 7.21-8.35x RT warm, downstream Whisper mean_p=0.8762, SIR 23.01 dB.
  - `--tier surgical` (extreme heavy-metal guitar wall / whisper tracks):
    `mel_band_roformer_kim_ft2_bleedless_unwa.ckpt` (`overlap=2`, FP16 autocast),
    measured 1.91x RT, mean_p=0.8870, 0 guitar bleed.

Separates all song chapters (`is_song_chapter`) AND any `"noisy": true` chapters or
`mc_segments` from `manifest.json`, respects `tail_trim_sec` (t=0.0 strictly untouched!),
and lands 16kHz mono vocals atomically into `<proj-dir>\audio\vocals_16k\<id>_vocals.wav`.
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import time
import wave
from pathlib import Path
from typing import Any

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from lcs_common import (
    TOOL_ROOT,
    atomic_write_json,
    find_manifest_path,
    is_song_chapter,
    load_manifest,
    normalize_chapter_id,
    read_json,
    run_subprocess_utf8,
    setup_d_drive_env,
)

MODEL_DIR = TOOL_ROOT / "models" / "audio_separator"
_MDXC_EXTS = {".ckpt", ".pth", ".pt", ".th"}


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        return (wf.getnframes() / float(sr)) if sr > 0 else 0.0


def _run_ffmpeg(args: list[str]) -> None:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args]
    res = run_subprocess_utf8(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed (rc={res.returncode}): {' '.join(cmd)}\n{res.stderr}")


def _validate_tail_trim(raw_val: Any, cid: str) -> float:
    try:
        val = float(raw_val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid tail_trim_sec for {cid}: {raw_val!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"Invalid tail_trim_sec for {cid}: {val} (must be > 0)")
    return val


def _clear_gpu_cache() -> None:
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
        except Exception:
            pass


def _is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    if any(k in msg for k in ("out of memory", "hipoutofmemory", "hiperroroutofmemory", "cuda out of memory")):
        return True
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    return False


def _select_vocals_stem(out_files: Any, tmp_dir: Path, ch: str) -> tuple[Path, list[Path]]:
    if not out_files:
        raise RuntimeError(f"Separator returned no output files for {ch}")
    resolved: list[Path] = []
    for raw_f in out_files:
        p = Path(raw_f)
        if not p.is_absolute():
            p = tmp_dir / p
        resolved.append(p)
    voc = next((p for p in resolved if "vocal" in p.name.lower()), None)
    if voc is None:
        if len(resolved) == 1:
            voc = resolved[0]
        else:
            raise RuntimeError(
                f"Could not identify vocals stem for {ch} from outputs: {[p.name for p in resolved]}"
            )
    if not voc.exists():
        raise FileNotFoundError(f"Expected separated vocals stem missing for {ch}: {voc}")
    return voc, resolved


def _build_separator(
    Separator: Any,
    *,
    is_rocm: bool,
    is_onnx: bool,
    tmp_dir: Path,
    model_name: str,
    batch_size: int,
    overlap: int | float,
) -> Any:
    if is_onnx:
        sep = Separator(
            model_file_dir=str(MODEL_DIR),
            output_dir=str(tmp_dir),
            output_format="WAV",
            output_single_stem="Vocals",
            use_soundfile=True,
            use_directml=(not is_rocm),
            mdx_params={
                "hop_length": 1024,
                "segment_size": 256,
                "overlap": float(overlap),
                "batch_size": int(batch_size),
                "enable_denoise": False,
            },
        )
    else:
        sep = Separator(
            model_file_dir=str(MODEL_DIR),
            output_dir=str(tmp_dir),
            output_format="WAV",
            output_single_stem="Vocals",
            use_autocast=is_rocm,
            use_soundfile=True,
            mdxc_params={
                "segment_size": 256,
                "override_model_segment_size": False,
                "batch_size": int(batch_size),
                "overlap": int(overlap),
            },
        )
    sep.load_model(model_filename=model_name)
    return sep


def _resolve_source_audio(
    ch: str,
    in_dir: Path,
    proj: Path,
    mc_src_hints: dict[str, Path],
) -> Path:
    for ext in (".flac", ".wav"):
        cand = in_dir / f"{ch}{ext}"
        if cand.exists():
            return cand
    hint = mc_src_hints.get(ch)
    if hint is not None and hint.exists():
        return hint
    for sub in (proj / "audio" / "chapters_16k", proj / "audio" / "mc_clips"):
        for ext in (".flac", ".wav"):
            cand = sub / f"{ch}{ext}"
            if cand.exists():
                return cand
    raise FileNotFoundError(f"Missing source audio for {ch} in {in_dir}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="AMD Radeon 780M vocal separation (ROCm 10.2 MDX23C-HQ fast / MelBand-RoFormer surgical)."
    )
    ap.add_argument("--proj-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--in-dir", type=Path, default=None, help="Source chapter dir (defaults to audio/chapters_flac or chapters_wav)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output vocals dir (defaults to audio/vocals_16k)")
    ap.add_argument("--backend", choices=("rocm", "dml"), default="rocm", help="GPU backend (default: rocm)")
    ap.add_argument(
        "--tier",
        choices=("fast", "surgical"),
        default="fast",
        help="ROCm tier: fast (MDX23C-HQ ov=1, ~7.2-8.3x RT) or surgical (MelBand FT2-bleedless ov=2, ~1.91x RT)",
    )
    ap.add_argument("--model", default=None, help="Override model filename")
    ap.add_argument(
        "--chapters",
        type=str,
        default=None,
        help="Comma-separated chapter/MC IDs (e.g. ch05,ch13); defaults to all song chapters + noisy MCs in manifest",
    )
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument(
        "--overlap",
        type=float,
        default=None,
        help="MDXC int overlap >= 1 (default: 1 for fast, 2 for surgical) or MDX float overlap in (0, 1) (default 0.25)",
    )
    ap.add_argument("--no-trim", action="store_true", help="Disable manifest tail_trim_sec trimming")
    ap.add_argument("--force", action="store_true", help="Re-separate even if <id>_vocals.wav already exists")
    args = ap.parse_args()

    if args.batch_size < 1:
        raise SystemExit(f"--batch-size must be >= 1, got {args.batch_size}")

    proj = args.proj_dir.resolve()
    is_rocm = args.backend == "rocm"
    tmp_dir = proj / "tmp" / "sep_work"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    extra_env = {
        "TEMP": str(tmp_dir),
        "TMP": str(tmp_dir),
        "TMPDIR": str(tmp_dir),
    }
    if is_rocm:
        extra_env["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
    setup_d_drive_env(proj, extra=extra_env)

    manifest_p = find_manifest_path(proj, explicit=args.manifest)
    if args.manifest is not None or manifest_p.exists():
        manifest, _ = load_manifest(proj, explicit=args.manifest)
    else:
        manifest = {}

    in_dir = args.in_dir
    if in_dir is None:
        for cand in (proj / "audio" / "chapters_flac", proj / "audio" / "chapters_wav", proj / "audio" / "chapters_16k"):
            if cand.exists():
                in_dir = cand
                break
        if in_dir is None:
            in_dir = proj / "audio" / "chapters_flac"
    out_dir = args.out_dir or (proj / "audio" / "vocals_16k")
    out_dir.mkdir(parents=True, exist_ok=True)

    tail_trims: dict[str, float] = {}
    default_targets: list[str] = []
    mc_src_hints: dict[str, Path] = {}

    for ch in manifest.get("chapters", []):
        if not isinstance(ch, dict):
            continue
        cid = normalize_chapter_id(ch.get("chapter_id") or ch.get("id"))
        if not cid:
            continue
        if (is_song_chapter(ch) or bool(ch.get("noisy"))) and cid not in default_targets:
            default_targets.append(cid)
        if ch.get("tail_trim_sec") is not None:
            tail_trims[cid] = _validate_tail_trim(ch["tail_trim_sec"], cid)

    for m in manifest.get("mc_segments") or []:
        if not isinstance(m, dict):
            continue
        mid = normalize_chapter_id(m.get("mc_id") or m.get("chapter_id") or m.get("id"))
        if not mid:
            continue
        if m.get("wav_16k_path"):
            wp = Path(m["wav_16k_path"])
            mc_src_hints[mid] = wp if wp.is_absolute() else (proj / wp)
        if bool(m.get("noisy")):
            if mid not in default_targets:
                default_targets.append(mid)
            if m.get("tail_trim_sec") is not None:
                tail_trims[mid] = _validate_tail_trim(m["tail_trim_sec"], mid)

    if args.chapters:
        targets = list(
            dict.fromkeys(
                cid
                for raw in args.chapters.split(",")
                if (cid := normalize_chapter_id(raw))
            )
        )
    else:
        targets = default_targets

    if not targets:
        raise SystemExit(
            "No target chapters found; pass --chapters ch02,ch03 or provide manifest.json "
            "with song chapters or noisy MC segments."
        )

    pending = [c for c in targets if args.force or not (out_dir / f"{c}_vocals.wav").exists()]
    if not pending:
        print("[sep] All requested chapters already separated.", flush=True)
        return 0

    default_rocm_model = (
        "mel_band_roformer_kim_ft2_bleedless_unwa.ckpt"
        if args.tier == "surgical"
        else "MDX23C-8KFFT-InstVoc_HQ.ckpt"
    )
    default_rocm_ov = 2 if args.tier == "surgical" else 1
    model_name = args.model or (default_rocm_model if is_rocm else "Kim_Vocal_2.onnx")
    model_ext = Path(model_name).suffix.lower()
    is_onnx = model_ext == ".onnx"
    is_mdxc = model_ext in _MDXC_EXTS

    if is_rocm:
        if is_onnx:
            raise SystemExit(
                f"Model '{model_name}' (.onnx) is incompatible with --backend rocm "
                "(would silently fall back to CPU); use --backend dml or a .ckpt MDXC/RoFormer model."
            )
        import torch

        if not torch.cuda.is_available():
            raise SystemExit(
                "ROCm backend requested but torch.cuda.is_available() is False; "
                "run with venv_rocm\\Scripts\\python.exe!"
            )
        provider_label = f"ROCm HIP ({torch.cuda.get_device_name(0)}, fp16 autocast, tier={args.tier})"
    else:
        if is_mdxc:
            raise SystemExit(
                f"Model '{model_name}' ({model_ext}) is PyTorch/MDXC and incompatible with --backend dml; "
                "use --backend rocm or an .onnx MDX model."
            )
        try:
            import onnxruntime as ort

            avail_providers = list(ort.get_available_providers())
        except Exception as exc:
            raise SystemExit(f"DirectML backend requested but onnxruntime failed to load: {exc}") from exc
        if "DmlExecutionProvider" not in avail_providers:
            raise SystemExit(
                f"DirectML backend requested but DmlExecutionProvider is NOT available "
                f"(available providers: {avail_providers}). Use --backend rocm or install onnxruntime-directml."
            )
        provider_label = "DmlExecutionProvider (verified)"

    # Validate overlap bounds according to model architecture.
    overlap_val: int | float
    if is_onnx:
        ov_f = float(args.overlap) if args.overlap is not None else 0.25
        if not math.isfinite(ov_f) or not (0.0 < ov_f < 1.0):
            raise SystemExit(
                f"Invalid --overlap {ov_f} for MDX (.onnx) model '{model_name}': must satisfy 0 < overlap < 1."
            )
        overlap_val = ov_f
    else:
        ov_raw = args.overlap if args.overlap is not None else float(default_rocm_ov)
        if not math.isfinite(ov_raw) or ov_raw < 1.0 or ov_raw != int(ov_raw):
            raise SystemExit(
                f"Invalid --overlap {ov_raw} for MDXC model '{model_name}': must be an integer >= 1."
            )
        overlap_val = int(ov_raw)

    from audio_separator.separator import Separator

    t_all = time.perf_counter()
    cur_batch_size = int(args.batch_size)
    sep = _build_separator(
        Separator,
        is_rocm=is_rocm,
        is_onnx=is_onnx,
        tmp_dir=tmp_dir,
        model_name=model_name,
        batch_size=cur_batch_size,
        overlap=overlap_val,
    )
    print(
        f"[sep] Loaded {model_name} on {provider_label} (batch={cur_batch_size}, overlap={overlap_val}) "
        f"in {time.perf_counter() - t_all:.2f}s | pending={len(pending)}",
        flush=True,
    )

    # Preserve previously recorded trim metadata for untouched files in out_dir.
    prior_trims: dict[str, float | None] = {}
    for prev_report in (out_dir / "separation_report.json", out_dir / "manifest.json"):
        if prev_report.exists():
            try:
                prev_data = read_json(prev_report)
                if isinstance(prev_data, dict):
                    for entry in prev_data.get("all_vocals") or []:
                        if isinstance(entry, dict) and entry.get("chapter"):
                            prior_trims[str(entry["chapter"])] = entry.get("trimmed_tail_at_sec")
                    break
            except Exception:
                pass

    records: list[dict[str, Any]] = []
    batch_trim_map: dict[str, float | None] = {}

    for idx, ch in enumerate(pending, 1):
        src = _resolve_source_audio(ch, in_dir, proj, mc_src_hints)
        dst = out_dir / f"{ch}_vocals.wav"
        trim_sec = None if args.no_trim else tail_trims.get(ch)

        t1 = time.perf_counter()
        cleanup_paths: list[Path] = []
        try:
            sep_input = src
            if trim_sec is not None:
                trim_wav = tmp_dir / f"{ch}.{os.getpid()}_trim_input.wav"
                cleanup_paths.append(trim_wav)
                _run_ffmpeg([
                    "-i", str(src),
                    "-t", f"{trim_sec:.3f}",
                    "-c:a", "pcm_s24le", "-rf64", "auto",
                    str(trim_wav),
                ])
                sep_input = trim_wav

            try:
                out_files = sep.separate(str(sep_input))
            except Exception as exc:
                if _is_oom_error(exc) and cur_batch_size > 1:
                    print(
                        f"[sep] WARNING: OOM on {ch} with batch_size={cur_batch_size}; "
                        "clearing VRAM and retrying with batch_size=1...",
                        file=sys.stderr,
                        flush=True,
                    )
                    del sep
                    _clear_gpu_cache()
                    cur_batch_size = 1
                    sep = _build_separator(
                        Separator,
                        is_rocm=is_rocm,
                        is_onnx=is_onnx,
                        tmp_dir=tmp_dir,
                        model_name=model_name,
                        batch_size=cur_batch_size,
                        overlap=overlap_val,
                    )
                    out_files = sep.separate(str(sep_input))
                else:
                    raise

            voc_48k, all_stems = _select_vocals_stem(out_files, tmp_dir, ch)
            cleanup_paths.extend(all_stems)

            # Stage temp 16k WAV inside out_dir so os.replace never crosses drives (WinError 17).
            tmp_16k = out_dir / f".{ch}_vocals.{os.getpid()}.tmp.wav"
            cleanup_paths.append(tmp_16k)
            _run_ffmpeg([
                "-i", str(voc_48k),
                "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                str(tmp_16k),
            ])
            os.replace(tmp_16k, dst)
        finally:
            for p in cleanup_paths:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            _clear_gpu_cache()

        dt = time.perf_counter() - t1
        dur = wav_duration(dst)
        batch_trim_map[ch] = trim_sec
        rec = {
            "chapter": ch,
            "model": model_name,
            "backend": args.backend,
            "batch_size": cur_batch_size,
            "file": str(dst),
            "trimmed_tail_at_sec": trim_sec,
            "duration_sec": round(dur, 3),
            "bytes": dst.stat().st_size,
            "elapsed_sec": round(dt, 2),
            "speed_x": round(dur / dt, 2) if dt > 0 else 0.0,
        }
        records.append(rec)
        print(
            f"[sep {idx}/{len(pending)}] {ch}: dur={rec['duration_sec']}s "
            f"(trim={trim_sec}) -> {dst.name} in {rec['elapsed_sec']}s ({rec['speed_x']}x RT)",
            flush=True,
        )

    all_files: list[dict[str, Any]] = []
    for p in sorted(out_dir.glob("*_vocals.wav")):
        cid = p.name[: -len("_vocals.wav")]
        if cid in batch_trim_map:
            applied_trim = batch_trim_map[cid]
        elif cid in prior_trims:
            applied_trim = prior_trims[cid]
        else:
            applied_trim = None if args.no_trim else tail_trims.get(cid)
        all_files.append({
            "chapter": cid,
            "file": str(p),
            "trimmed_tail_at_sec": applied_trim,
            "duration_sec": round(wav_duration(p), 3),
            "bytes": p.stat().st_size,
        })

    report = {
        "model": model_name,
        "provider": provider_label,
        "backend": args.backend,
        "no_trim": bool(args.no_trim),
        "batch_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "batch_runs": records,
        "all_vocals": all_files,
    }
    atomic_write_json(out_dir / "separation_report.json", report)
    atomic_write_json(out_dir / "manifest.json", report)
    print(
        f"[sep] Batch complete: {len(records)} chapters in {time.perf_counter() - t_all:.1f}s | "
        f"total vocals={len(all_files)} -> {out_dir / 'separation_report.json'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
