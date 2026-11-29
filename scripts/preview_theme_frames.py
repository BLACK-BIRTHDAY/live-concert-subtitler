#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Fast Visual Preview & Final QA Contact Sheet Generator (Phase 0.2 + §5.3).

Two modes:
  1. `--mode style` (Phase 0.2 — 10-second theme confirmation sheet):
     Extracts 3 representative real MKV frames (Title Card, Bilingual Lyric with
     divider, MC cue with Speaker_Tag), synthesizes a temporary sample `.ass`
     using `build_ass_unified` + `ass_core` for `--band`, burns with temporary
     static `fontsdir`, labels each panel with cue category + timestamp + theme
     fonts, stitches into a single PNG/JPG contact sheet, and cleans up all temp
     files in `try...finally`.

  2. `--mode verify` (§5.3 — 1-image final visual QA contact sheet):
     Parses a final `[Fonts]`-embedded `--ass`, auto-selects up to 9 distinct
     active event categories (`Title Card`, `Regular Lyric`, `Climax/Chorus`,
     `Whisper/Spoken`, `Top Track/Narration`, `SFX`, `MC`, `Curtain Call`),
     stages an apostrophe-safe `.ass` copy in a D-drive temp dir, renders each
     real MKV frame with FFmpeg WITHOUT `:fontsdir` (genuinely exercising
     libass `[Fonts]` memory decode), scans stderr for `Parsed_ass` fallback /
     missing-glyph warnings, stitches labeled tiles into 1 image, and cleans up
     all temp files in `try...finally`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from ass_core import (  # noqa: E402
    FontRegistry,
    TimedCue,
    ass_time_to_cs,
    load_theme,
    resolve_theme_path,
    sanitize_ass_field,
    write_ass_bom_crlf,
)
import build_ass_unified  # noqa: E402
from lcs_common import (  # noqa: E402
    TOOL_ROOT,
    read_json,
    run_subprocess_utf8,
    setup_d_drive_env,
)

_FALLBACK_STYLE_TS: tuple[float, float, float] = (60.0, 900.0, 2400.0)
_STYLE_PANEL_SLOTS: tuple[tuple[str, float], ...] = (
    ("Title Card", 3.5),
    ("Lyric", 13.5),
    ("MC", 23.5),
)
_CLIMAX_TAG_RE = re.compile(
    r"\\fscx10[3-9]|\\fscx1[1-9]\d|\\bord(?:6\.[89]|[7-9]\.|1\d\.)|\\1c&HFFFFFF&",
    re.IGNORECASE,
)
_TOP_AN8_RE = re.compile(r"\\an8(?![a-zA-Z])")
_FALLBACK_WARN_RE = re.compile(r"Glyph .* not found|fallback", re.IGNORECASE)
_CURTAIN_HINT_RE = re.compile(r"curtain|ending|encore|アンコール|カーテンコール|終演|谢幕|安可", re.IGNORECASE)


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool) or val == "":
        return None
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _fmt_hms(sec: float) -> str:
    tenths = max(0, int(round(float(sec) * 10.0)))
    s_tot, t = divmod(tenths, 10)
    m_tot, s = divmod(s_tot, 60)
    h, m = divmod(m_tot, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{t}"


def _escape_ffmpeg_filter_path(p: Path) -> str:
    return str(p.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", r"\'")


def _is_ass_ffmpeg_log(line: str) -> bool:
    return ("Parsed_ass" in line) or ("[ass" in line) or ("libass" in line.lower())


def _make_ffmpeg_safe_tempdir(proj_dir: Path | None) -> Path:
    """Create a D-drive temp dir guaranteed free of apostrophes for FFmpeg filter paths."""
    env_map = setup_d_drive_env(proj_dir)
    base = Path(env_map["TMPDIR"])
    if "'" in str(base.resolve()):
        base = TOOL_ROOT / "tmp"
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="preview_frames_", dir=str(base)))


def probe_video_duration(mkv_path: Path) -> float | None:
    """Return video duration in seconds via `ffprobe`, or None if unavailable."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(mkv_path),
    ]
    try:
        res = run_subprocess_utf8(cmd, capture_output=True, text=True, timeout=20.0)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0:
        return None
    return _safe_float((res.stdout or "").strip().splitlines()[0] if (res.stdout or "").strip() else None)


def _clamp_ts(ts: float, total_dur: float | None) -> float:
    t = max(0.0, float(ts))
    if total_dur is not None and math.isfinite(total_dur) and total_dur > 0.0:
        hi = max(0.0, total_dur - 1.0)
        t = min(t, hi)
    return round(t, 2)


def pick_style_timestamps(
    probe_data: dict[str, Any] | None,
    total_dur: float | None = None,
) -> list[float]:
    """Select 3 representative timestamps `[opening/title, mid-song, mc/encore]` for Phase 0.2 preview.

    Uses `probe_data["chapters"]` when available (opening ~10% of ch01/ch02,
    mid-song ~35%, MC/encore ~70%), falling back to `[60.0, 900.0, 2400.0]`
    clamped cleanly to `total_dur`.
    """
    dur = _safe_float(total_dur)
    chapters: list[tuple[float, float, str]] = []
    if isinstance(probe_data, dict):
        if dur is None or dur <= 0.0:
            fmt = probe_data.get("format")
            if isinstance(fmt, dict):
                dur = _safe_float(fmt.get("duration"))
        for ch in probe_data.get("chapters") or []:
            if not isinstance(ch, dict):
                continue
            st = _safe_float(ch.get("start_time", ch.get("start_sec", ch.get("start"))))
            en = _safe_float(ch.get("end_time", ch.get("end_sec", ch.get("end"))))
            if st is None or en is None or en <= st:
                continue
            tags = ch.get("tags") if isinstance(ch.get("tags"), dict) else {}
            title = str(tags.get("title") or ch.get("title") or "").strip()
            chapters.append((st, en, title))
        chapters.sort(key=lambda c: c[0])
        if (dur is None or dur <= 0.0) and chapters:
            dur = max(c[1] for c in chapters)

    if chapters:
        eff_dur = dur if (dur is not None and dur > 0.0) else max(c[1] for c in chapters)
        # 1. Opening / Title card: ~10% of ch01 (or ch02 if ch01 is a brief <45s intro)
        c_open = chapters[1] if (len(chapters) >= 2 and (chapters[0][1] - chapters[0][0]) < 45.0) else chapters[0]
        t_open = c_open[0] + 0.10 * (c_open[1] - c_open[0])

        # 2. Mid-song bright stage (~35% of concert)
        target_mid = 0.35 * eff_dur
        mid_ch = next((c for c in chapters if c[0] <= target_mid <= c[1]), chapters[min(len(chapters) - 1, max(0, int(len(chapters) * 0.35)))])
        t_mid = mid_ch[0] + 0.35 * (mid_ch[1] - mid_ch[0])
        if abs(t_mid - t_open) < 2.0 and eff_dur > 10.0:
            t_mid = target_mid

        # 3. MC / Encore (~70% of concert, preferring an explicit MC/Encore chapter if titled)
        mc_named = [c for c in chapters if re.search(r"\b(mc|encore|talk)\b|アンコール", c[2], re.IGNORECASE)]
        if mc_named:
            chosen_mc = mc_named[-1] if len(mc_named) == 1 else mc_named[len(mc_named) // 2]
            t_mc = 0.5 * (chosen_mc[0] + chosen_mc[1])
        else:
            target_late = 0.70 * eff_dur
            late_ch = next((c for c in chapters if c[0] <= target_late <= c[1]), chapters[min(len(chapters) - 1, max(0, int(len(chapters) * 0.70)))])
            t_mc = late_ch[0] + 0.50 * (late_ch[1] - late_ch[0])
            if abs(t_mc - t_mid) < 2.0 and eff_dur > 10.0:
                t_mc = target_late

        return [_clamp_ts(t_open, eff_dur), _clamp_ts(t_mid, eff_dur), _clamp_ts(t_mc, eff_dur)]

    # Fallback when probe chapters are absent
    if dur is not None and dur > 0.0:
        if dur >= 2410.0:
            raw = list(_FALLBACK_STYLE_TS)
        else:
            raw = [
                min(_FALLBACK_STYLE_TS[0], 0.10 * dur),
                min(_FALLBACK_STYLE_TS[1], 0.35 * dur),
                min(_FALLBACK_STYLE_TS[2], 0.70 * dur),
            ]
        return [_clamp_ts(t, dur) for t in raw]

    return [round(t, 2) for t in _FALLBACK_STYLE_TS]


def _classify_ass_event_category(
    style: str,
    actor: str,
    raw_text: str,
    mid_sec: float,
    max_end_sec: float,
) -> str | None:
    st_l = style.strip().lower()
    if not st_l or st_l == "fx_draw":
        return None
    if st_l.startswith("title_"):
        if st_l == "title_main":
            is_curtain = bool(_CURTAIN_HINT_RE.search(actor) or _CURTAIN_HINT_RE.search(raw_text))
            if is_curtain or (max_end_sec >= 120.0 and mid_sec >= 0.90 * max_end_sec):
                return "Curtain Call"
            return "Title Card"
        return None
    if st_l.startswith("sfx_"):
        return "SFX"
    if st_l.startswith("whisper_") or st_l.startswith("spoken_"):
        return "Whisper/Spoken"
    if (
        "_top_" in st_l
        or st_l.endswith("_top")
        or st_l.startswith("narr_")
        or st_l.startswith("relay_")
        or bool(_TOP_AN8_RE.search(raw_text))
    ):
        return "Top Track/Narration"
    if st_l.startswith("mc_") or st_l in ("speaker_tag", "spoken_tag"):
        if _CURTAIN_HINT_RE.search(actor):
            return "Curtain Call"
        return "MC"
    if st_l.startswith("rap_") or st_l.startswith("chorusbg_"):
        return "Climax/Chorus"
    if st_l.startswith("lyric_"):
        if _CLIMAX_TAG_RE.search(raw_text):
            return "Climax/Chorus"
        return "Regular Lyric"
    return None


def pick_verify_timestamps_from_ass(
    ass_text: str,
    max_panels: int = 9,
) -> list[tuple[str, float]]:
    """Auto-select up to `max_panels` `(category, timestamp_sec)` probes covering active ASS categories.

    Categories covered (when present):
      `Title Card`, `Regular Lyric`, `Climax/Chorus`, `Whisper/Spoken`,
      `Top Track/Narration`, `SFX`, `MC`, `Curtain Call`.
    """
    if max_panels <= 0 or not ass_text:
        return []

    parsed: list[tuple[str, str, str, float, float]] = []
    max_end = 0.0
    for ln in ass_text.splitlines():
        if not ln.startswith("Dialogue:"):
            continue
        parts = ln[9:].strip().split(",", 9)
        if len(parts) < 10:
            continue
        try:
            s_cs = ass_time_to_cs(parts[1])
            e_cs = ass_time_to_cs(parts[2])
        except Exception:
            continue
        if e_cs <= s_cs:
            continue
        s_sec = s_cs / 100.0
        e_sec = e_cs / 100.0
        if e_sec > max_end:
            max_end = e_sec
        parsed.append((parts[3].strip(), parts[4].strip(), parts[9], s_sec, e_sec))

    if not parsed:
        return []

    cat_candidates: dict[str, list[float]] = {}
    for style, actor, raw_text, s_sec, e_sec in parsed:
        # Sample at 55% so fade-in and vector clip bloom animations are fully visible
        mid = round(s_sec + 0.55 * (e_sec - s_sec), 2)
        cat = _classify_ass_event_category(style, actor, raw_text, mid, max_end)
        if cat is None:
            continue
        cat_candidates.setdefault(cat, []).append(mid)

    # Deduplicate candidate timestamps per category while preserving chronological order
    for cat in list(cat_candidates.keys()):
        vals = sorted(cat_candidates[cat])
        deduped: list[float] = []
        for t in vals:
            if not deduped or (t - deduped[-1]) >= 2.0:
                deduped.append(t)
        cat_candidates[cat] = deduped

    category_order = [
        "Title Card",
        "Regular Lyric",
        "Climax/Chorus",
        "Whisper/Spoken",
        "Top Track/Narration",
        "SFX",
        "MC",
        "Curtain Call",
    ]

    picked: list[tuple[str, float]] = []
    picked_ts: list[float] = []

    def _far_enough(t: float, min_sep: float = 2.0) -> bool:
        return all(abs(t - pt) >= min_sep for pt in picked_ts)

    for cat in category_order:
        if len(picked) >= max_panels:
            break
        cands = cat_candidates.get(cat) or []
        if not cands:
            continue
        # For Curtain Call pick the latest; for Regular Lyric pick median; for Title Card pick earliest
        if cat == "Curtain Call":
            ordered = list(reversed(cands))
        elif cat == "Regular Lyric":
            mid_idx = len(cands) // 2
            ordered = [cands[mid_idx]] + [c for i, c in enumerate(cands) if i != mid_idx]
        else:
            ordered = cands
        chosen = next((t for t in ordered if _far_enough(t, 2.0)), ordered[0])
        picked.append((cat, chosen))
        picked_ts.append(chosen)

    # Fill up to max_panels with spread-out extra Lyric / MC samples when timeline is long
    if len(picked) < max_panels:
        for extra_cat, label in (("Regular Lyric", "Regular Lyric (Late)"), ("MC", "MC (Late)"), ("Title Card", "Title Card (Mid)")):
            if len(picked) >= max_panels:
                break
            cands = cat_candidates.get(extra_cat) or []
            for t in reversed(cands):
                if _far_enough(t, 60.0):
                    picked.append((label, t))
                    picked_ts.append(t)
                    break

    picked.sort(key=lambda item: item[1])
    return picked[:max_panels]


def _synthesize_style_sample_ass(
    theme: dict[str, Any],
    freg: FontRegistry,
    out_ass: Path,
) -> dict[str, Any]:
    """Synthesize a minimal 3-cue sample ASS (Title Card, Lyric, MC) using `build_ass_unified`."""
    build_ass_unified.load_external_plugins(theme)

    members = theme.get("members") or {}
    sample_speaker = ""
    for mk, mv in members.items():
        if mk.lower() != "all" and isinstance(mv, dict):
            sample_speaker = str(mv.get("display_zh") or mk).strip()
            if sample_speaker:
                break
    if not sample_speaker:
        sample_speaker = "主唱"

    display_name = str(theme.get("display_name") or theme.get("band") or "LIVE")
    title_cards_data = {
        "cards": [
            {
                "kind": "song",
                "chapter_id": "ch01",
                "timestamp_sec": 0.0,
                "duration_sec": 8.0,
                "setlist_no": "01",
                "title_ja": "星屑のステージ",
                "title_zh": "星尘舞台",
                "reading": "ほしくずのすてーじ",
                "credits_zh": f"主题预览 · {display_name}",
            }
        ]
    }
    sample_cues = [
        TimedCue(
            chapter_id="ch02",
            idx=0,
            kind="lyric",
            start_cs=1000,
            end_cs=1800,
            ja="この夜を越えて 光の先へ",
            zh="跨越今夜 奔向光芒彼端",
        ),
        TimedCue(
            chapter_id="ch03",
            idx=1,
            kind="mc",
            start_cs=2000,
            end_cs=2800,
            ja="みんな今日は本当にありがとう！",
            zh="今天真的非常感谢大家！",
            speaker=sample_speaker,
        ),
    ]

    max_dur_cs = 3000
    card_evs, _ = build_ass_unified.render_title_cards(title_cards_data, {"ch01": 900}, max_dur_cs, theme, freg)
    cue_evs, _ = build_ass_unified.convert_cues_unified(sample_cues, theme, freg)
    all_events = card_evs + cue_evs
    final_styles = build_ass_unified._ensure_synthesized_styles(theme["styles"], all_events, freg)

    script_info = [
        "[Script Info]",
        f"Title: {sanitize_ass_field(display_name)} Style Preview",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.709",
        "PlayResX: 1920",
        "PlayResY: 1080",
        "Timer: 100.0000",
    ]
    write_ass_bom_crlf(out_ass, script_info, final_styles, all_events)
    role_fonts = ", ".join(
        f"{r}:{info.get('family', '')}"
        for r, info in (theme.get("fonts", {}).get("roles") or {}).items()
        if isinstance(info, dict) and info.get("family")
    )
    return {
        "band": theme.get("band", ""),
        "display_name": display_name,
        "scheme_name": str(theme.get("scheme_name") or ""),
        "role_fonts": role_fonts,
        "speaker": sample_speaker,
        "events": len(all_events),
    }


def _load_cjk_font(size: int = 18) -> Any:
    from PIL import ImageFont

    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    candidates = [
        win_fonts / "msyhbd.ttc",
        win_fonts / "msyh.ttc",
        win_fonts / "simhei.ttf",
        win_fonts / "arialbd.ttf",
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]
    for fp in candidates:
        if fp.is_file():
            try:
                return ImageFont.truetype(str(fp), size)
            except Exception:
                pass
    return ImageFont.load_default()


def _fit_label(draw: Any, text: str, font: Any, max_w: int) -> str:
    if not text or draw.textlength(text, font=font) <= max_w:
        return text
    ell = "..."
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if draw.textlength(text[:mid] + ell, font=font) <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return (text[:lo] + ell) if lo > 0 else ell


def _stitch_contact_sheet(
    panels: list[tuple[Path, str]],
    out_path: Path,
    *,
    header_lines: list[str],
    cols: int = 3,
) -> Path:
    from PIL import Image, ImageDraw

    if not panels:
        raise RuntimeError("No rendered panels available to stitch contact sheet.")

    readable: list[tuple[Path, str]] = []
    w0, h0 = 0, 0
    for img_p, label in panels:
        with Image.open(img_p) as im:
            im.load()
            if w0 == 0:
                w0, h0 = im.size
        readable.append((img_p, label))

    eff_cols = max(1, min(cols, len(readable)))
    rows = max(1, math.ceil(len(readable) / eff_cols))
    pad = 8
    header_font = _load_cjk_font(20)
    sub_font = _load_cjk_font(15)
    label_font = _load_cjk_font(17)

    header_h = 16 + len(header_lines) * 26 if header_lines else 0
    canvas_w = eff_cols * w0 + (eff_cols + 1) * pad
    canvas_h = header_h + rows * h0 + (rows + 1) * pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas, "RGBA")

    if header_lines:
        draw.rectangle([0, 0, canvas_w, header_h], fill=(26, 30, 40, 255))
        y_hdr = 10
        for idx, line in enumerate(header_lines):
            fnt = header_font if idx == 0 else sub_font
            col = (242, 245, 250, 255) if idx == 0 else (188, 200, 218, 255)
            fitted = _fit_label(draw, line, fnt, canvas_w - 24)
            draw.text((12, y_hdr), fitted, fill=col, font=fnt)
            y_hdr += 26

    max_lbl_w = max(60, w0 - 24)
    for idx, (img_p, label) in enumerate(readable):
        rr, cc = divmod(idx, eff_cols)
        x0 = pad + cc * (w0 + pad)
        y0 = header_h + pad + rr * (h0 + pad)
        with Image.open(img_p) as im:
            rgb = im.convert("RGB")
            if rgb.size != (w0, h0):
                rgb = rgb.resize((w0, h0))
            canvas.paste(rgb, (x0, y0))

        lbl = _fit_label(draw, label, label_font, max_lbl_w)
        bx0, by0, bx1, by1 = draw.textbbox((x0 + 10, y0 + 8), lbl, font=label_font)
        draw.rectangle(
            [max(x0 + 3, bx0 - 6), max(y0 + 3, by0 - 4), min(x0 + w0 - 3, bx1 + 6), min(y0 + h0 - 3, by1 + 4)],
            fill=(10, 14, 22, 210),
        )
        draw.text((x0 + 10, y0 + 8), lbl, fill=(255, 255, 255, 255), font=label_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower()
    fmt = "JPEG" if ext in (".jpg", ".jpeg") else "PNG"
    tmp_out = out_path.parent / f".{out_path.name}.{os.getpid()}.tmp{ext or '.png'}"
    try:
        if fmt == "JPEG":
            canvas.save(tmp_out, format="JPEG", quality=92)
        else:
            canvas.save(tmp_out, format="PNG")
        os.replace(tmp_out, out_path)
    except BaseException:
        try:
            tmp_out.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return out_path


def _render_frame(
    mkv_path: Path,
    mkv_ts: float,
    ass_ts: float,
    ass_esc: str,
    dst_png: Path,
    *,
    tile_width: int,
    fontsdir_esc: str | None = None,
    loglevel: str = "error",
    timeout_sec: float = 45.0,
) -> tuple[bool, str]:
    ass_filter = (
        f"ass='{ass_esc}':fontsdir='{fontsdir_esc}'"
        if fontsdir_esc is not None
        else f"ass='{ass_esc}'"
    )
    vf = f"setpts=PTS-STARTPTS+{ass_ts:.3f}/TB,{ass_filter},scale={tile_width}:-2"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        loglevel,
        "-y",
        "-ss",
        f"{mkv_ts:.3f}",
        "-i",
        str(mkv_path),
        "-frames:v",
        "1",
        "-vf",
        vf,
        str(dst_png),
    ]
    try:
        proc = run_subprocess_utf8(cmd, capture_output=True, text=True, timeout=timeout_sec)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    ok = proc.returncode == 0 and dst_png.is_file() and dst_png.stat().st_size > 0
    return ok, proc.stderr or ""


def run_style_mode(args: argparse.Namespace) -> int:
    if not args.band:
        print("[preview] ERROR: --band is required for --mode style.", file=sys.stderr)
        return 2

    mkv_path = args.mkv.resolve()
    if not mkv_path.is_file():
        print(f"[preview] ERROR: MKV not found: {mkv_path}", file=sys.stderr)
        return 1

    theme_path = resolve_theme_path(args.band)
    theme = load_theme(theme_path)

    probe_data: dict[str, Any] | None = None
    probe_cand = args.probe_json
    if probe_cand is None and args.proj_dir is not None:
        for p in (args.proj_dir / "audio" / "probe.json", args.proj_dir / "probe.json"):
            if p.is_file():
                probe_cand = p
                break
    if probe_cand is not None and probe_cand.is_file():
        probe_data = read_json(probe_cand)

    total_dur = probe_video_duration(mkv_path)
    if args.timestamps:
        raw_ts = [_clamp_ts(t, total_dur) for t in args.timestamps[:3]]
        while len(raw_ts) < 3:
            raw_ts.append(raw_ts[-1])
        timestamps = raw_ts
    else:
        timestamps = pick_style_timestamps(probe_data, total_dur)

    tmp_dir = _make_ffmpeg_safe_tempdir(args.proj_dir)
    try:
        fonts_dir = tmp_dir / "fonts"
        freg = FontRegistry(theme, fonts_dir)
        sample_ass = tmp_dir / "style_preview.ass"
        meta = _synthesize_style_sample_ass(theme, freg, sample_ass)

        ass_esc = _escape_ffmpeg_filter_path(sample_ass)
        fonts_esc = _escape_ffmpeg_filter_path(fonts_dir)

        jobs = [
            (idx, slot_name, timestamps[idx], sample_ts, tmp_dir / f"panel_{idx:02d}.png")
            for idx, (slot_name, sample_ts) in enumerate(_STYLE_PANEL_SLOTS)
        ]

        def _do(job: tuple[int, str, float, float, Path]) -> tuple[int, str, float, Path, bool, str]:
            idx, slot_name, mkv_t, sample_t, dst = job
            ok, err = _render_frame(
                mkv_path,
                mkv_t,
                sample_t,
                ass_esc,
                dst,
                tile_width=args.tile_width,
                fontsdir_esc=fonts_esc,
                loglevel="error",
            )
            return idx, slot_name, mkv_t, dst, ok, err

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            results = sorted(ex.map(_do, jobs), key=lambda r: r[0])

        panels: list[tuple[Path, str]] = []
        for idx, slot_name, mkv_t, dst, ok, err in results:
            if not ok:
                raise RuntimeError(f"Failed rendering style panel {slot_name} @ {mkv_t:.2f}s: {err[:300]}")
            panels.append((dst, f"[{slot_name}] @ {_fmt_hms(mkv_t)}"))

        header = [
            f"Style Preview | {meta['display_name']} ({meta['band']}) — {meta['scheme_name']}",
            f"Fonts: {meta['role_fonts']} | Sample MC Speaker: {meta['speaker']}",
        ]
        out_p = _stitch_contact_sheet(panels, args.out.resolve(), header_lines=header, cols=args.cols)
        print(
            f"[preview] PASS [style] band={meta['band']} panels={len(panels)} "
            f"ts={[round(t, 2) for t in timestamps]} -> {out_p}",
            flush=True,
        )
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_verify_mode(args: argparse.Namespace) -> int:
    if args.ass is None:
        print("[preview] ERROR: --ass is required for --mode verify.", file=sys.stderr)
        return 2

    mkv_path = args.mkv.resolve()
    ass_path = args.ass.resolve()
    if not mkv_path.is_file():
        print(f"[preview] ERROR: MKV not found: {mkv_path}", file=sys.stderr)
        return 1
    if not ass_path.is_file():
        print(f"[preview] ERROR: ASS not found: {ass_path}", file=sys.stderr)
        return 1

    ass_text = ass_path.read_text(encoding="utf-8-sig", errors="replace")
    if args.timestamps:
        picks = [(f"Custom #{i + 1}", round(max(0.0, float(t)), 2)) for i, t in enumerate(args.timestamps)]
    else:
        picks = pick_verify_timestamps_from_ass(ass_text, max_panels=9)
    if not picks:
        print("[preview] ERROR: No active Dialogue timestamps found in ASS.", file=sys.stderr)
        return 1

    tmp_dir = _make_ffmpeg_safe_tempdir(args.proj_dir)
    try:
        # Stage an apostrophe-safe copy of the final embedded ASS; render WITHOUT :fontsdir!
        staged_ass = tmp_dir / "verify_embedded.ass"
        shutil.copy2(ass_path, staged_ass)
        ass_esc = _escape_ffmpeg_filter_path(staged_ass)

        jobs = [
            (idx, cat, ts, tmp_dir / f"verify_{idx:02d}.png")
            for idx, (cat, ts) in enumerate(picks)
        ]

        def _do(job: tuple[int, str, float, Path]) -> tuple[int, str, float, Path, bool, str]:
            idx, cat, ts, dst = job
            ok, stderr = _render_frame(
                mkv_path,
                ts,
                ts,
                ass_esc,
                dst,
                tile_width=args.tile_width,
                fontsdir_esc=None,
                loglevel="verbose",
            )
            return idx, cat, ts, dst, ok, stderr

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(jobs))) as ex:
            results = sorted(ex.map(_do, jobs), key=lambda r: r[0])

        panels: list[tuple[Path, str]] = []
        fallback_warnings: list[str] = []
        for idx, cat, ts, dst, ok, stderr in results:
            if not ok:
                raise RuntimeError(f"Failed rendering verify panel #{idx + 1} [{cat}] @ {ts:.2f}s: {stderr[:300]}")
            for ln in stderr.splitlines():
                if _is_ass_ffmpeg_log(ln) and _FALLBACK_WARN_RE.search(ln):
                    fallback_warnings.append(f"#{idx + 1} [{cat}] @ {ts:.2f}s: {ln.strip()}")
            panels.append((dst, f"#{idx + 1:02d} [{cat}] @ {_fmt_hms(ts)}"))

        header = [
            f"Final Visual QA (NO fontsdir) | {ass_path.name} | Panels: {len(panels)}",
            f"Parsed_ass fallback/missing-glyph warnings: {len(fallback_warnings)}",
        ]
        out_p = _stitch_contact_sheet(panels, args.out.resolve(), header_lines=header, cols=args.cols)

        if fallback_warnings:
            for w in fallback_warnings[:15]:
                print(f"[preview] WARN (libass fallback): {w}", file=sys.stderr, flush=True)
            print(
                f"[preview] FAIL [verify] panels={len(panels)} fallback_warnings={len(fallback_warnings)} -> {out_p}",
                file=sys.stderr,
                flush=True,
            )
            return 1

        print(
            f"[preview] PASS [verify] panels={len(panels)} fallback_warnings=0 -> {out_p}",
            flush=True,
        )
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Render Phase 0.2 theme confirmation sheets (--mode style) or §5.3 final visual QA sheets (--mode verify)."
    )
    ap.add_argument("--mode", choices=("style", "verify"), required=True, help="Preview mode: 'style' or 'verify'.")
    ap.add_argument("--mkv", type=Path, required=True, help="Source concert MKV/MP4 video path.")
    ap.add_argument("--out", type=Path, required=True, help="Output contact sheet image path (.png or .jpg).")
    ap.add_argument("--proj-dir", type=Path, default=None, help="Optional project dir (D: temp + probe.json lookup).")
    ap.add_argument("--band", type=str, default=None, help="Band key/alias or theme JSON path (required for --mode style).")
    ap.add_argument("--ass", type=Path, default=None, help="Final embedded .ass path (required for --mode verify).")
    ap.add_argument("--timestamps", type=float, nargs="+", default=None, help="Optional override timestamps (seconds).")
    ap.add_argument("--probe-json", type=Path, default=None, help="Optional ffprobe JSON path (for --mode style).")
    ap.add_argument("--cols", type=int, default=3, help="Grid columns (default: 3).")
    ap.add_argument("--tile-width", type=int, default=640, help="Tile width in pixels (default: 640).")
    args = ap.parse_args(argv)

    if args.cols < 1:
        ap.error("--cols must be >= 1")
    if args.tile_width < 160:
        ap.error("--tile-width must be >= 160")

    if args.mode == "style":
        return run_style_mode(args)
    return run_verify_mode(args)


if __name__ == "__main__":
    sys.exit(main())
