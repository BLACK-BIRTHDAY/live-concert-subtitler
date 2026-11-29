#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Progress Dashboard & Idempotent Stage Orchestrator for Live Concert Subtitler.

Inspects a concert project directory (`--stage status`) or executes deterministic
pipeline stages (`ingest`, `audio`, `mc`, `align`, `build-verify`, `archive`) with
fail-fast error propagation and full `--dry-run` support.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path
from typing import Any

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from lcs_common import (  # noqa: E402
    TOOL_ROOT,
    find_first_existing,
    find_manifest_path,
    is_song_chapter,
    normalize_chapter_id,
    read_json,
    resolve_dual_day_candidates,
    run_subprocess_utf8,
    setup_d_drive_env,
)

SCRIPTS_DIR = Path(__file__).resolve().parent
VENV_PY = TOOL_ROOT / "venv" / "Scripts" / "python.exe"
ROCM_PY = TOOL_ROOT / "venv_rocm" / "Scripts" / "python.exe"
MC_TYPES = frozenset({"mc", "narration", "relay", "curtain_call"})


def _py_exe(rocm: bool = False) -> str:
    cand = ROCM_PY if rocm else VENV_PY
    return str(cand) if cand.is_file() else sys.executable


def _extract_mc_ids(manifest: dict[str, Any]) -> list[str]:
    mc_segs = manifest.get("mc_segments")
    if isinstance(mc_segs, list) and mc_segs:
        return [
            str(m.get("mc_id") or m.get("chapter_id") or m.get("id") or "").strip()
            for m in mc_segs
            if isinstance(m, dict) and str(m.get("mc_id") or m.get("chapter_id") or m.get("id") or "").strip()
        ]
    out: list[str] = []
    for ch in manifest.get("chapters") or []:
        if isinstance(ch, dict) and str(ch.get("type") or "").strip().lower() in MC_TYPES:
            cid = normalize_chapter_id(ch.get("chapter_id") or ch.get("id"))
            if cid:
                out.append(cid)
    return out


def _count_mc_translated(mc_bi_path: Path) -> tuple[int, int, int]:
    """Return `(translated_zh, speaker_locked, total_cues)` from `mc_bilingual.json`."""
    try:
        data = read_json(mc_bi_path)
    except Exception:
        return 0, 0, 0
    items: list[dict[str, Any]] = []
    if isinstance(data, list):
        items = [x for x in data if isinstance(x, dict)]
    elif isinstance(data, dict):
        for k in ("segments", "lines"):
            if isinstance(data.get(k), list):
                items = [x for x in data[k] if isinstance(x, dict)]
                break
        if not items:
            for k in ("mcs", "mc_segments", "groups", "chapters"):
                if isinstance(data.get(k), list):
                    for g in data[k]:
                        if isinstance(g, dict):
                            items.extend(x for x in (g.get("segments") or g.get("lines") or []) if isinstance(x, dict))
    zh_done = sum(1 for it in items if str(it.get("zh") or "").strip())
    locked = sum(1 for it in items if bool(it.get("speaker_locked")) or bool(str(it.get("speaker") or "").strip()))
    return zh_done, locked, len(items)


def _tag(done: int, total: int, *, optional_empty: bool = False) -> str:
    if total == 0:
        return "PASS" if optional_empty else "MISSING"
    if done >= total:
        return "PASS"
    return "TODO" if done > 0 else "MISSING"


def collect_project_status(proj_dir: Path) -> dict[str, Any]:
    """Inspect `<proj_dir>` artifacts and return structured stage counts, tags, and next recommended command."""
    proj = Path(proj_dir).resolve()
    probe_p = find_first_existing([proj / "audio" / "probe.json", proj / "probe.json"])
    struct_p = find_first_existing([proj / "audio" / "chapter_audio_structure.json"])
    man_p = find_manifest_path(proj)
    manifest: dict[str, Any] = {}
    if man_p.is_file():
        try:
            loaded = read_json(man_p)
            if isinstance(loaded, dict):
                manifest = loaded
        except Exception:
            manifest = {}

    chapters = [c for c in (manifest.get("chapters") or []) if isinstance(c, dict)]
    song_cids = [
        normalize_chapter_id(c.get("chapter_id") or c.get("id"))
        for c in chapters
        if is_song_chapter(c) and normalize_chapter_id(c.get("chapter_id") or c.get("id"))
    ]
    mc_ids = _extract_mc_ids(manifest)
    total_ch = len(chapters)
    band = str(manifest.get("band") or "").strip()
    source_mkv = str(manifest.get("source_mkv") or "").strip()

    flac_dir = proj / "audio" / "chapters_flac"
    wav16_dir = proj / "audio" / "chapters_16k"
    voc_dir = proj / "audio" / "vocals_16k"
    asr_dir = proj / "align" / "asr"
    align_dir = proj / "align"
    mc_asr_dir = proj / "mc_asr"
    mc_cs_dir = proj / "preview" / "mc_contact_sheets"
    mc_bi_p = proj / "translations" / "mc_bilingual.json"
    mc_aligned_p = align_dir / "mc_aligned.json"
    out_dir = proj / "output"

    flac_cnt = len(list(flac_dir.glob("*.flac"))) if flac_dir.is_dir() else 0
    wav16_cnt = len(list(wav16_dir.glob("*.wav"))) if wav16_dir.is_dir() else 0
    voc_cnt = sum(1 for cid in song_cids if (voc_dir / f"{cid}_vocals.wav").is_file()) if song_cids else (
        len(list(voc_dir.glob("*_vocals.wav"))) if voc_dir.is_dir() else 0
    )
    asr_cnt = sum(1 for cid in song_cids if (asr_dir / f"{cid}_asr.json").is_file()) if song_cids else (
        len(list(asr_dir.glob("*_asr.json"))) if asr_dir.is_dir() else 0
    )
    song_bi_cnt = sum(
        1
        for cid in song_cids
        if find_first_existing(resolve_dual_day_candidates(proj, [f"translations/{cid}_bilingual.json"])) is not None
    )
    song_aligned_cnt = sum(1 for cid in song_cids if (align_dir / f"{cid}_aligned.json").is_file())

    mc_asr_cnt = 0
    mc_cs_cnt = 0
    for mid in mc_ids:
        norm_m = normalize_chapter_id(mid)
        if find_first_existing([
            mc_asr_dir / f"{mid}_whisper_mc.json",
            mc_asr_dir / f"{mid.lower()}_whisper_mc.json",
            mc_asr_dir / f"{norm_m}_whisper_mc.json",
        ]) is not None:
            mc_asr_cnt += 1
        if find_first_existing([
            mc_cs_dir / f"{mid}_speakers.json",
            mc_cs_dir / f"{mid}_diarize.json",
            mc_cs_dir / f"{norm_m}_speakers.json",
            mc_cs_dir / f"{norm_m}_diarize.json",
        ]) is not None or (mc_cs_dir.is_dir() and any(mc_cs_dir.glob(f"{mid}_sheet_*.jpg"))):
            mc_cs_cnt += 1

    mc_zh_done, mc_spk_done, mc_cues_total = _count_mc_translated(mc_bi_p) if mc_bi_p.is_file() else (0, 0, 0)
    ass_files = sorted(out_dir.glob("*.ass")) if out_dir.is_dir() else []
    verify_p = find_first_existing([out_dir / "verify_report.json", proj / "verify_report.json"])
    verify_passed: bool | None = None
    if verify_p is not None:
        try:
            vr = read_json(verify_p)
            if isinstance(vr, dict):
                verify_passed = bool(vr.get("passed", vr.get("all_passed", False)))
        except Exception:
            verify_passed = False

    n_songs = len(song_cids)
    n_mcs = len(mc_ids)
    chapters_ready = (flac_cnt >= total_ch and wav16_cnt >= total_ch) if total_ch > 0 else (flac_cnt > 0 and wav16_cnt > 0)
    ingest_done = int(probe_p is not None) + int(struct_p is not None) + int(man_p.is_file()) + int(chapters_ready)

    items = [
        {"key": "probe_json", "status": "PASS" if probe_p else "MISSING", "done": int(bool(probe_p)), "total": 1, "detail": str(probe_p.relative_to(proj)) if probe_p else "missing"},
        {"key": "chapter_audio_structure", "status": "PASS" if struct_p else "MISSING", "done": int(bool(struct_p)), "total": 1, "detail": "present" if struct_p else "missing"},
        {"key": "manifest", "status": "PASS" if man_p.is_file() else "MISSING", "done": int(man_p.is_file()), "total": 1, "detail": f"chapters={total_ch}, songs={n_songs}, mcs={n_mcs}" if man_p.is_file() else "missing"},
        {"key": "chapters_flac", "status": _tag(flac_cnt, total_ch or 1), "done": flac_cnt, "total": total_ch, "detail": f"{flac_cnt}/{total_ch}"},
        {"key": "chapters_16k", "status": _tag(wav16_cnt, total_ch or 1), "done": wav16_cnt, "total": total_ch, "detail": f"{wav16_cnt}/{total_ch}"},
        {"key": "vocals_16k", "status": _tag(voc_cnt, n_songs, optional_empty=bool(man_p.is_file() and n_songs == 0)), "done": voc_cnt, "total": n_songs, "detail": f"{voc_cnt}/{n_songs}"},
        {"key": "song_asr", "status": _tag(asr_cnt, n_songs, optional_empty=bool(man_p.is_file() and n_songs == 0)), "done": asr_cnt, "total": n_songs, "detail": f"{asr_cnt}/{n_songs}"},
        {"key": "song_translations", "status": _tag(song_bi_cnt, n_songs, optional_empty=bool(man_p.is_file() and n_songs == 0)), "done": song_bi_cnt, "total": n_songs, "detail": f"{song_bi_cnt}/{n_songs}"},
        {"key": "song_aligned", "status": _tag(song_aligned_cnt, n_songs, optional_empty=bool(man_p.is_file() and n_songs == 0)), "done": song_aligned_cnt, "total": n_songs, "detail": f"{song_aligned_cnt}/{n_songs}"},
        {"key": "mc_asr", "status": _tag(mc_asr_cnt, n_mcs, optional_empty=bool(man_p.is_file() and n_mcs == 0)), "done": mc_asr_cnt, "total": n_mcs, "detail": f"{mc_asr_cnt}/{n_mcs}"},
        {"key": "mc_contact_sheets", "status": _tag(mc_cs_cnt, n_mcs, optional_empty=bool(man_p.is_file() and n_mcs == 0)), "done": mc_cs_cnt, "total": n_mcs, "detail": f"{mc_cs_cnt}/{n_mcs}"},
        {"key": "mc_bilingual", "status": "PASS" if (n_mcs == 0 and man_p.is_file()) or (mc_bi_p.is_file() and mc_cues_total > 0 and mc_zh_done >= mc_cues_total) else ("TODO" if mc_bi_p.is_file() else "MISSING"), "done": mc_zh_done, "total": mc_cues_total, "detail": f"zh={mc_zh_done}/{mc_cues_total}, spk={mc_spk_done}/{mc_cues_total}" if mc_bi_p.is_file() else "missing"},
        {"key": "mc_aligned", "status": "PASS" if (n_mcs == 0 and man_p.is_file()) or mc_aligned_p.is_file() else "MISSING", "done": int(mc_aligned_p.is_file()), "total": 1 if n_mcs > 0 else 0, "detail": "present" if mc_aligned_p.is_file() else ("n/a (0 MCs)" if n_mcs == 0 and man_p.is_file() else "missing")},
        {"key": "output_ass", "status": "PASS" if ass_files else "MISSING", "done": len(ass_files), "total": 1, "detail": ", ".join(p.name for p in ass_files[:3]) if ass_files else "missing"},
        {"key": "verify_report", "status": "PASS" if verify_passed is True else ("TODO" if verify_p is not None else "MISSING"), "done": int(verify_passed is True), "total": 1, "detail": f"passed={verify_passed} ({verify_p.name})" if verify_p else "missing"},
    ]

    band_flag = f" --band {band}" if band else " --band <band>"
    mkv_flag = f' --mkv "{source_mkv}"' if source_mkv else " --mkv <video.mkv>"
    base_cmd = f'python "{SCRIPTS_DIR / "run_pipeline.py"}" --proj-dir "{proj}"'
    if ingest_done < 4:
        next_cmd = f"{base_cmd}{mkv_flag}{band_flag if band else ''} --stage ingest"
    elif n_songs > 0 and (voc_cnt < n_songs or asr_cnt < n_songs):
        next_cmd = f"{base_cmd} --stage audio --mode colab"
    elif n_mcs > 0 and (mc_asr_cnt < n_mcs or not mc_bi_p.is_file()):
        next_cmd = f"{base_cmd}{mkv_flag}{band_flag if band else ''} --stage mc"
    elif n_songs > 0 and song_bi_cnt < n_songs:
        next_cmd = f"# Prepare remaining song translations ({song_bi_cnt}/{n_songs}) via library_manager.py export / prepare-song"
    elif (n_songs > 0 and song_aligned_cnt < n_songs) or (n_mcs > 0 and mc_zh_done > 0 and not mc_aligned_p.is_file()):
        next_cmd = f"{base_cmd} --stage align"
    elif n_mcs > 0 and mc_bi_p.is_file() and mc_zh_done == 0:
        next_cmd = f"# Fill speakers & zh translations in {mc_bi_p}, then run: {base_cmd} --stage align"
    elif not ass_files or verify_passed is not True:
        next_cmd = f"{base_cmd}{band_flag} --stage build-verify"
    else:
        next_cmd = f"{base_cmd}{band_flag} --stage archive"

    return {
        "proj_dir": str(proj),
        "band": band,
        "source_mkv": source_mkv,
        "total_chapters": total_ch,
        "song_chapters": song_cids,
        "mc_ids": mc_ids,
        "counts": {
            "chapters_flac": flac_cnt,
            "chapters_16k": wav16_cnt,
            "vocals_16k": voc_cnt,
            "song_asr": asr_cnt,
            "song_translations": song_bi_cnt,
            "song_aligned": song_aligned_cnt,
            "mc_asr": mc_asr_cnt,
            "mc_contact_sheets": mc_cs_cnt,
            "mc_bilingual_zh": mc_zh_done,
            "mc_bilingual_total": mc_cues_total,
            "mc_aligned": int(mc_aligned_p.is_file()),
            "output_ass": len(ass_files),
            "verify_passed": verify_passed,
        },
        "items": items,
        "next_command": next_cmd,
    }


def print_status_dashboard(status: dict[str, Any]) -> None:
    print("=== Live Concert Subtitler Pipeline Status ===")
    print(f"Project : {status['proj_dir']}")
    if status.get("band"):
        print(f"Band    : {status['band']}")
    print("-" * 74)
    print(f"{'ARTIFACT':26s} | {'STATUS':8s} | DETAIL")
    print("-" * 74)
    for it in status["items"]:
        print(f"{it['key']:26s} | [{it['status']:7s}] | {it['detail']}")
    print("-" * 74)
    print(f"Next recommended: {status['next_command']}")


def build_stage_commands(
    stage: str,
    args: argparse.Namespace,
    status: dict[str, Any] | None = None,
) -> list[list[str]]:
    """Build exact subprocess command lists for an executable pipeline stage."""
    proj = args.proj_dir.resolve()
    st = status if status is not None else collect_project_status(proj)
    band = (args.band or st.get("band") or "").strip()
    mkv_path: Path | None = args.mkv.resolve() if args.mkv is not None else (
        Path(st["source_mkv"]) if st.get("source_mkv") else None
    )
    py = _py_exe(rocm=False)
    rocm_py = _py_exe(rocm=True)
    cmds: list[list[str]] = []

    if stage == "ingest":
        exp_ch = int(st["total_chapters"])
        has_chapters = (
            (
                (st["counts"]["chapters_flac"] >= exp_ch and st["counts"]["chapters_16k"] >= exp_ch)
                if exp_ch > 0
                else (st["counts"]["chapters_flac"] > 0 and st["counts"]["chapters_16k"] > 0)
            )
            and any(it["key"] == "probe_json" and it["status"] == "PASS" for it in st["items"])
        )
        if args.force or not has_chapters:
            if mkv_path is None:
                raise ValueError("--mkv is required for --stage ingest when chapters are not yet extracted.")
            cmd = [py, "-B", str(SCRIPTS_DIR / "extract_and_analyze_chapters.py"), "--mkv", str(mkv_path), "--proj-dir", str(proj)]
            if not args.force and (st["counts"]["chapters_flac"] > 0 or st["counts"]["chapters_16k"] > 0):
                cmd.append("--skip-existing")
            cmds.append(cmd)

        man_exists = find_manifest_path(proj).is_file()
        init_cmd = [py, "-B", str(SCRIPTS_DIR / "init_manifest.py"), "--proj-dir", str(proj)]
        if band:
            init_cmd.extend(["--band", band])
        if man_exists and not args.force:
            init_cmd.append("--validate-only")
        elif args.force:
            init_cmd.append("--force")
        cmds.append(init_cmd)
        return cmds

    if stage == "audio":
        if args.mode == "colab":
            cmd = [
                py, "-B", str(SCRIPTS_DIR / "colab_async_runner.py"),
                "--task", "song-pack",
                "--proj-dir", str(proj),
                "--gpu-chain", str(args.gpu_chain),
                "--auto-fallback",
            ]
            if args.session:
                cmd.extend(["--session", str(args.session), "--reuse-session"])
            if args.force:
                cmd.append("--force")
            cmds.append(cmd)
        else:
            sep_cmd = [rocm_py, "-B", str(SCRIPTS_DIR / "separate_vocals_dml.py"), "--proj-dir", str(proj), "--tier", "fast"]
            if args.force:
                sep_cmd.append("--force")
            cmds.append(sep_cmd)
            cmds.append([py, "-B", str(SCRIPTS_DIR / "fast_lrc_check.py"), "--proj-dir", str(proj)])
            asr_cmd = [
                py, "-B", str(SCRIPTS_DIR / "run_asr_batch.py"),
                "--proj-dir", str(proj),
                "--fast-lrc-report", str(proj / "align" / "fast_lrc_report.json"),
            ]
            if args.force:
                asr_cmd.append("--force")
            cmds.append(asr_cmd)
            gap_cmd = [py, "-B", str(SCRIPTS_DIR / "recover_asr_gaps.py"), "--proj-dir", str(proj)]
            if args.force:
                gap_cmd.append("--force")
            cmds.append(gap_cmd)
        return cmds

    if stage == "mc":
        tr_cmd = [py, "-B", str(SCRIPTS_DIR / "transcribe_mc_local.py"), "--proj-dir", str(proj)]
        if not args.force:
            tr_cmd.append("--skip-existing")
        cmds.append(tr_cmd)

        if mkv_path is not None:
            diar_cmd = [py, "-B", str(SCRIPTS_DIR / "diarize_contact_sheet.py"), "--proj-dir", str(proj), "--mkv", str(mkv_path)]
            if band:
                diar_cmd.extend(["--band", band])
            if args.lineup:
                diar_cmd.extend(["--lineup", args.lineup])
            cmds.append(diar_cmd)
        else:
            print("[pipeline] Note: skipping diarize_contact_sheet.py (--mkv not provided).", flush=True)

        draft_cmd = [py, "-B", str(SCRIPTS_DIR / "draft_mc_bilingual.py"), "--proj-dir", str(proj)]
        if band:
            draft_cmd.extend(["--band", band])
        if args.force:
            draft_cmd.append("--force")
        cmds.append(draft_cmd)
        return cmds

    if stage == "align":
        if st["counts"]["song_translations"] > 0 or (args.dry_run and len(st["song_chapters"]) > 0):
            cmds.append([py, "-B", str(SCRIPTS_DIR / "align_lyrics.py"), "--proj-dir", str(proj)])
        if st["counts"]["mc_bilingual_zh"] > 0:
            cmds.append([py, "-B", str(SCRIPTS_DIR / "align_mc.py"), "--proj-dir", str(proj)])
        if not cmds:
            raise ValueError(
                "No ready song translations (`chXX_bilingual.json`) or translated MC cues (`mc_bilingual.json` with non-empty zh) found."
            )
        return cmds

    if stage == "build-verify":
        if not args.band:
            raise ValueError("--band is required for --stage build-verify.")
        eff_band = args.band.strip()
        out_ass = args.out_ass.resolve() if args.out_ass is not None else (proj / "output" / f"{proj.name}_{eff_band}_embedded.ass")
        raw_base = out_ass.stem[:-9] if out_ass.stem.endswith("_embedded") else out_ass.stem
        raw_ass = out_ass.with_name(f"{raw_base}_raw.ass")
        report_p = out_ass.parent / "verify_report.json"

        cmds.append([
            py, "-B", str(SCRIPTS_DIR / "build_ass_unified.py"),
            "--band", eff_band,
            "--proj-dir", str(proj),
            "--out-ass", str(raw_ass),
        ])
        cmds.append([
            py, "-B", str(SCRIPTS_DIR / "embed_fonts_ass.py"),
            "--src-ass", str(raw_ass),
            "--out-ass", str(out_ass),
            "--theme", eff_band,
        ])
        ver_cmd = [
            py, "-B", str(SCRIPTS_DIR / "verify_ass_gates.py"),
            "--ass", str(out_ass),
            "--proj-dir", str(proj),
            "--out-report", str(report_p),
        ]
        if mkv_path is not None:
            ver_cmd.extend(["--video", str(mkv_path)])
        if args.allow_skip:
            ver_cmd.append("--allow-skip")
        cmds.append(ver_cmd)
        return cmds

    if stage == "archive":
        if not args.band:
            raise ValueError("--band is required for --stage archive.")
        eff_band = args.band.strip()
        arch_cmd = [py, "-B", str(SCRIPTS_DIR / "library_manager.py"), "archive", "--band", eff_band, "--proj-dir", str(proj)]
        if args.force:
            arch_cmd.append("--force")
        cmds.append(arch_cmd)

        mc_aligned_p = proj / "align" / "mc_aligned.json"
        wav16_dir = proj / "audio" / "chapters_16k"
        has_audio_src = (mkv_path is not None) or wav16_dir.is_dir()
        if mc_aligned_p.is_file() and has_audio_src:
            man_p = find_manifest_path(proj)
            enroll_cmd = [
                py, "-B", str(SCRIPTS_DIR / "voiceprint_manager.py"), "enroll",
                "--band", eff_band,
                "--mc-aligned", str(mc_aligned_p),
                "--manifest", str(man_p),
                "--append",
            ]
            if args.lineup:
                enroll_cmd.extend(["--lineup", args.lineup])
            if mkv_path is not None:
                enroll_cmd.extend(["--mkv", str(mkv_path)])
            else:
                enroll_cmd.extend(["--wav-dir", str(wav16_dir)])
            cmds.append(enroll_cmd)
        return cmds

    raise ValueError(f"Unsupported stage: {stage!r}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live Concert Subtitler progress dashboard & idempotent stage orchestrator.")
    ap.add_argument("--proj-dir", type=Path, required=True, help="Concert project directory on D: drive.")
    ap.add_argument("--band", type=str, default=None, help="Band name/alias (required for build-verify and archive).")
    ap.add_argument("--mkv", type=Path, default=None, help="Optional source concert MKV/MP4 video path.")
    ap.add_argument("--lineup", type=str, default=None, help="Optional voiceprint lineup preset or VA subset.")
    ap.add_argument("--mode", choices=("colab", "local"), default="colab", help="Audio separation/ASR mode (default: colab).")
    ap.add_argument("--gpu-chain", type=str, default="L4,A100", help="Colab GPU failover chain (default: L4,A100).")
    ap.add_argument("--session", type=str, default=None, help="Optional Colab session ID to reuse (--reuse-session).")
    ap.add_argument(
        "--stage",
        choices=("status", "ingest", "audio", "mc", "align", "build-verify", "archive"),
        default="status",
        help="Pipeline stage to inspect or execute (default: status).",
    )
    ap.add_argument("--out-ass", type=Path, default=None, help="Optional final embedded ASS output path for build-verify.")
    ap.add_argument("--allow-skip", action="store_true", help="Forward --allow-skip to verify_ass_gates.py.")
    ap.add_argument("--dry-run", action="store_true", help="Print planned commands without executing.")
    ap.add_argument("--force", action="store_true", help="Force re-execution of stages/outputs.")
    args = ap.parse_args(argv)

    proj = args.proj_dir.resolve()
    status = collect_project_status(proj)

    if args.stage == "status":
        print_status_dashboard(status)
        return 0

    try:
        cmds = build_stage_commands(args.stage, args, status=status)
    except ValueError as exc:
        print(f"[pipeline] ERROR: {exc}", file=sys.stderr, flush=True)
        return 2

    if args.dry_run:
        print(f"[pipeline] DRY-RUN stage={args.stage} ({len(cmds)} step(s)):")
        for idx, cmd in enumerate(cmds, 1):
            print(f"  [{idx}/{len(cmds)}] {shlex.join(cmd)}")
        return 0

    setup_d_drive_env(proj)
    for idx, cmd in enumerate(cmds, 1):
        print(f"[pipeline] [{idx}/{len(cmds)}] Running: {shlex.join(cmd)}", flush=True)
        proc = run_subprocess_utf8(cmd)
        if proc.returncode != 0:
            print(
                f"[pipeline] FAILED at step {idx}/{len(cmds)} (exit {proc.returncode}): {Path(cmd[2]).name if len(cmd) > 2 else cmd[0]}",
                file=sys.stderr,
                flush=True,
            )
            return int(proc.returncode)

    print(f"[pipeline] PASS stage={args.stage} ({len(cmds)} step(s) completed).", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
