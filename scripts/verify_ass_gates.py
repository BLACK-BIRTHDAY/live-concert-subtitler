#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Independent Verifier All-in-One Quality Gate (SKILL.md §5.1–§5.4, Rules #5–#12, Fail-Closed).

Audits a final single-file [Fonts]-embedded `.ass` DIRECTLY against the source MKV / fast 1-frame
lavfi canvas, audio manifest, ffprobe chapter boundaries, and separated 16kHz vocal WAVs —
zero trust in upstream logs.

Checks performed:
  1. §5.1 Encoding, Hygiene, Same-Track Overlap, Exact Centiseconds & Title-Card Boundaries:
     UTF-8 BOM, 100% pure CRLF, uncommented PlayRes 1920x1080 / TV.709 / ScaledBorderAndShadow: yes,
     0 OOB (exact integer cs), 0 out-of-order, 0 same-track Dialogue overlaps, 0 `<45cs` cues,
     0 unescaped braces, 0 furigana residue (finditer + 1-kana), 0 Traditional/kana leaks in ZH
     styles (OpenCC t2s + JP kana), and `<0.01s` title-card vs chapter boundary audit.
  2. Rule #10 Vector Zero-Origin + Black-Canvas Pixel Centroid Check:
     Block-tokenized `audit_vector_zero_origin` (`NON_ZERO_ORIGIN_NON_AN7_COUNT == 0`) +
     fast 1-frame `setpts` lavfi render checking divider horizontal centroid within `960 ± 2.0px`
     (auto-picks an active centered divider timestamp when `--centroid-ts` is omitted).
  3. §5.4 Independent `[Fonts]` UUdecode + Rule #11 Standalone `.ttf` + Multi-Face 100% `cmap` Audit:
     Strict ASS section header parsing, strict UUdecode validation, 0 `.ttc` & 0 VF `fvar`,
     per-`(family, bold, italic)` face cmap verification across 100% of visible chars.
  4. §5.2 Full 20ms Separated-Vocal RMS Audit (`--vocals-dir` & `--manifest`, or `--proj-dir`):
     Checks 0 silent hallucinations (`>60% < -45dB` or `p90 < -40dB`), 0/0/0 lead/trail/internal
     silence `>2.0s @ -40dB` (with optional guitar/instrumental bleed masking from `chapters_16k`),
     and 0 lyrics inside forbidden zones (`opening_se`, `solo`, `curtain_call`, `encore_wait`).
  5. §5.3 FFmpeg `-loglevel debug` Render WITHOUT `:fontsdir`:
     Uses real MKV (`--video`) or fast 1-frame `setpts` lavfi, auto-sampling timestamps to cover
     every active font face when `--verify-ts` is omitted. Asserts EVERY `[Fonts]` font loads,
     EVERY `fontselect:` selects an embedded font (zero system fallbacks), and 0 ASS warnings.

Fail-Closed Contract:
  Any unverified section (e.g. missing `--vocals-dir`/`--manifest` or missing `--max-dur`) is
  recorded as `"status": "SKIP"` (NEVER faked as `"passed": True`) and fails the overall exit code
  unless `--allow-skip` is explicitly specified.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from fontTools.ttLib import TTFont

from ass_core import (
    MIN_DURATION_CS,
    ZH_STYLE_GATE_RE,
    ZERO_WIDTH_CODEPOINTS,
    apply_override_block,
    ass_time_to_cs,
    ass_uu_decode,
    audit_vector_zero_origin,
    check_zh_simplified_text,
    find_furigana_violations,
    parse_ass_styles,
    parse_script_info,
)
from lcs_common import (
    TOOL_ROOT,
    atomic_write_json,
    find_first_existing,
    is_song_chapter,
    load_manifest,
    normalize_chapter_id,
    read_json,
    run_subprocess_utf8,
    setup_d_drive_env,
)
from lib_rms import (
    compute_bleed_mask,
    compute_rms_envelope,
    load_mono_16k,
    span_silence_metrics,
)

SECTION_HDR_RE = re.compile(
    r"^\[(Script Info|V4\+? Styles|Events|Fonts|Graphics|Aegisub [^\]]+)\]$",
    re.IGNORECASE,
)
_POS_RE = re.compile(r"\\pos\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")
_LYRIC_STYLE_RE = re.compile(
    r"^(?:Lyric|Rap|Whisper|Spoken|ChorusBG)(?:_Top)?_(?:JP|ZH)$",
    re.IGNORECASE,
)
_FORBIDDEN_CH_TYPES: frozenset[str] = frozenset({
    "opening_se", "solo", "curtain_call", "encore_wait", "instrumental", "se", "copyright_mute", "skip",
})


def _is_ass_ffmpeg_log(line: str) -> bool:
    return ("Parsed_ass" in line) or ("[ass" in line) or ("libass" in line.lower())


def _escape_ffmpeg_filter_path(p: Path) -> str:
    return str(p.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", r"\'")


def _resolve_ffmpeg_safe_dir(tmp_dir: Path) -> tuple[Path, bool]:
    """Return ``(dir_path, should_cleanup)`` guaranteed free of apostrophes on D: drive."""
    if "'" not in str(tmp_dir.resolve()):
        return tmp_dir, False
    safe_base = TOOL_ROOT / "tmp"
    safe_base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="verify_ff_", dir=str(safe_base))), True


def extract_embedded_fonts(text: str) -> dict[str, bytes]:
    """Extract UUencoded `[Fonts]` payloads using strict ASS section-header detection."""
    fonts: dict[str, bytes] = {}
    in_fonts = False
    cur_name: str | None = None
    cur_lines: list[str] = []
    for raw in text.splitlines():
        ln = raw.strip()
        if SECTION_HDR_RE.match(ln):
            if cur_name and cur_lines:
                fonts[cur_name] = ass_uu_decode(cur_lines)
                cur_name, cur_lines = None, []
            in_fonts = ln.lower() == "[fonts]"
            continue
        if not in_fonts or not ln:
            continue
        if ln.lower().startswith("fontname:"):
            if cur_name and cur_lines:
                fonts[cur_name] = ass_uu_decode(cur_lines)
            cur_name = ln.split(":", 1)[1].strip()
            cur_lines = []
        elif cur_name:
            cur_lines.append(ln)
    if cur_name and cur_lines:
        fonts[cur_name] = ass_uu_decode(cur_lines)
    return fonts


def _font_bold_italic(tf: TTFont) -> tuple[bool, bool]:
    sub_vals: list[str] = []
    for rec in tf["name"].names:
        if rec.nameID in (2, 17):
            try:
                sub_vals.append(rec.toUnicode().strip().lower())
            except Exception:
                pass
    sub_joined = " ".join(sub_vals)
    is_bold = "bold" in sub_joined
    is_italic = ("italic" in sub_joined) or ("oblique" in sub_joined)
    if "OS/2" in tf:
        fs_sel = int(getattr(tf["OS/2"], "fsSelection", 0))
        if fs_sel & 0x20:
            is_bold = True
        if fs_sel & 0x01:
            is_italic = True
    if "head" in tf:
        mac = int(getattr(tf["head"], "macStyle", 0))
        if mac & 0x01:
            is_bold = True
        if mac & 0x02:
            is_italic = True
    return is_bold, is_italic


def audit_embedded_fonts_and_cmap(text: str, tmp_dir: Path) -> dict[str, Any]:
    """§5.4: Decode `[Fonts]`, enforce 0 TTC / 0 VF fvar, and audit 100% visible chars per face cmap."""
    try:
        embedded = extract_embedded_fonts(text)
    except Exception as exc:
        return {"status": "FAIL", "passed": False, "error": f"UUdecode failed: {exc}"}

    if not embedded:
        return {"status": "FAIL", "passed": False, "error": "No [Fonts] section found in ASS"}

    face_cmaps: dict[tuple[str, bool, bool], set[int]] = {}
    fam_intersect_cmaps: dict[str, set[int]] = {}
    font_info: list[dict[str, Any]] = []
    ttc_violations: list[str] = []
    vf_violations: list[str] = []
    parse_errors: list[str] = []

    for fname, raw in embedded.items():
        if raw[:4] == b"ttcf":
            ttc_violations.append(fname)
            continue
        p = tmp_dir / fname
        p.write_bytes(raw)
        try:
            tf = TTFont(str(p))
        except Exception as exc:
            parse_errors.append(f"{fname}: {exc}")
            continue
        try:
            if "fvar" in tf:
                vf_violations.append(fname)
            best_cmap = tf.getBestCmap()
            if best_cmap is None:
                parse_errors.append(f"{fname}: getBestCmap() returned None")
                cmap: set[int] = set()
            else:
                cmap = set(best_cmap.keys())
            names: set[str] = set()
            for rec in tf["name"].names:
                if rec.nameID in (1, 16):
                    try:
                        val = rec.toUnicode().strip()
                        if val:
                            names.add(val)
                    except Exception:
                        pass
            is_bold, is_italic = _font_bold_italic(tf)
            for nm in names:
                face_cmaps[(nm, is_bold, is_italic)] = cmap
                if nm not in fam_intersect_cmaps:
                    fam_intersect_cmaps[nm] = set(cmap)
                else:
                    fam_intersect_cmaps[nm] &= cmap
            font_info.append({
                "embed_name": fname,
                "bytes": len(raw),
                "families": sorted(names),
                "bold": is_bold,
                "italic": is_italic,
                "glyphs": len(cmap),
            })
        finally:
            tf.close()

    def _lookup_cmap(fam: str, bold: bool, italic: bool) -> set[int] | None:
        for key in ((fam, bold, italic), (fam, bold, False), (fam, False, italic), (fam, False, False)):
            if key in face_cmaps:
                return face_cmaps[key]
        return fam_intersect_cmaps.get(fam)

    styles_map = parse_ass_styles(text)
    total_chars = 0
    missing: list[dict[str, Any]] = []
    unknown_fonts: set[str] = set()

    for ln_no, ln in enumerate(text.splitlines(), 1):
        if not ln.startswith("Dialogue:"):
            continue
        parts = ln[9:].strip().split(",", 9)
        if len(parts) < 10:
            continue
        style_name = parts[3].strip()
        base_style = styles_map.get(style_name, {"font": "", "bold": False, "italic": False, "alignment": "?"})
        cur_font = base_style["font"]
        cur_bold = bool(base_style["bold"])
        cur_italic = bool(base_style["italic"])
        cur_an = str(base_style.get("alignment", "?"))
        p_scale = 0

        for tok in re.split(r"(\{[^}]*\})", parts[9]):
            if not tok:
                continue
            if tok.startswith("{") and tok.endswith("}"):
                cur_font, cur_bold, cur_italic, cur_an, p_scale = apply_override_block(
                    tok[1:-1], base_style, styles_map, cur_font, cur_bold, cur_italic, cur_an, p_scale,
                )
                continue
            if p_scale > 0:
                continue
            cmap = _lookup_cmap(cur_font, cur_bold, cur_italic)
            if cmap is None:
                unknown_fonts.add(cur_font)
                continue
            clean = tok.replace(r"\N", "").replace(r"\n", "").replace(r"\h", "\u00a0")
            for ch in clean:
                cp = ord(ch)
                if cp <= 0x20 or cp in ZERO_WIDTH_CODEPOINTS:
                    continue
                total_chars += 1
                if cp not in cmap:
                    missing.append({
                        "line": ln_no, "font": cur_font, "bold": cur_bold, "italic": cur_italic,
                        "char": ch, "cp": f"U+{cp:04X}",
                    })

    ok = (not ttc_violations and not vf_violations and not parse_errors and not unknown_fonts and not missing)
    return {
        "status": "PASS" if ok else "FAIL",
        "embedded_fonts": font_info,
        "expected_embed_names": sorted(embedded.keys()),
        "embedded_families": sorted(fam_intersect_cmaps.keys()),
        "ttc_violations": ttc_violations,
        "vf_violations": vf_violations,
        "parse_errors": parse_errors,
        "total_chars_checked": total_chars,
        "unknown_fonts": sorted(unknown_fonts),
        "missing_glyphs_count": len(missing),
        "missing_samples": missing[:15],
        "passed": ok,
    }


def _classify_overlap_bucket(style_name: str, txt: str, style_align: str) -> str | None:
    st_l = style_name.lower()
    if st_l == "fx_draw":
        return None
    if st_l == "title_main":
        return "title_card"
    if st_l in ("title_sub", "title_sub_jp", "title_reading", "title_credits", "tech_meta"):
        return None
    if st_l in ("speaker_tag", "spoken_tag"):
        return "speaker_badge"

    m_pos = _POS_RE.search(txt)
    y_pos = float(m_pos.group(2)) if m_pos else None
    is_jp = st_l.endswith("_jp")
    is_zh = st_l.endswith("_zh")
    suffix = "jp" if is_jp else ("zh" if is_zh else st_l)

    if st_l.startswith("sfx_"):
        if y_pos is not None and ((is_jp and y_pos < 940.0) or (is_zh and y_pos < 990.0)):
            return f"sfx_upper_{suffix}"
        return f"bottom_{suffix}"

    is_top = ("_top" in st_l) or (style_align == "8") or bool(re.search(r"\\an8(?![a-zA-Z])", txt))
    return f"{'top' if is_top else 'bottom'}_{suffix}"


def _extract_chapter_boundaries_sec(
    probe_data: dict[str, Any] | None,
    manifest_data: dict[str, Any] | None,
) -> list[float]:
    bounds: list[float] = []
    if isinstance(probe_data, dict):
        for ch in probe_data.get("chapters") or []:
            if isinstance(ch, dict) and ch.get("start_time") is not None:
                try:
                    bounds.append(float(ch["start_time"]))
                except (TypeError, ValueError):
                    pass
    if not bounds and isinstance(manifest_data, dict):
        for ch in manifest_data.get("chapters") or []:
            if isinstance(ch, dict):
                v = ch.get("start_sec", ch.get("start"))
                if v is not None:
                    try:
                        bounds.append(float(v))
                    except (TypeError, ValueError):
                        pass
    return sorted(set(bounds))


def audit_section_5_1_and_rule10(
    ass_path: Path,
    max_dur: float | None,
    chapter_boundaries_sec: list[float] | None = None,
) -> dict[str, Any]:
    """§5.1 + Rule #10 audit using exact integer centiseconds, same-track overlaps, and OpenCC+kana ZH gate."""
    raw = ass_path.read_bytes()
    has_bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    lf_only = len(re.findall(r"(?<!\r)\n", text))
    cr_only = len(re.findall(r"\r(?!\n)", text))

    sinfo = parse_script_info(text)
    has_res = sinfo.get("playresx") == "1920" and sinfo.get("playresy") == "1080"
    has_709 = sinfo.get("ycbcr matrix", "").lower() == "tv.709"
    has_scaled = sinfo.get("scaledborderandshadow", "").lower() == "yes"

    styles_map = parse_ass_styles(text)
    max_dur_cs: int | None = int(math.floor(max_dur * 100.0 + 1e-9)) if max_dur is not None else None

    oob = 0
    bad_order = 0
    malformed: list[int] = []
    short_cues: list[dict[str, Any]] = []
    bad_braces: list[dict[str, Any]] = []
    furigana_hits: list[dict[str, Any]] = []
    trad_hits: list[dict[str, Any]] = []
    bucket_spans: dict[str, dict[tuple[int, int], int]] = {}
    title_card_starts_cs: set[int] = set()
    dialogues = 0

    for ln_no, ln in enumerate(text.splitlines(), 1):
        if not ln.startswith("Dialogue:"):
            continue
        dialogues += 1
        parts = ln[9:].strip().split(",", 9)
        if len(parts) < 10:
            malformed.append(ln_no)
            continue
        try:
            s_cs = ass_time_to_cs(parts[1])
            e_cs = ass_time_to_cs(parts[2])
        except Exception:
            malformed.append(ln_no)
            continue
        style = parts[3].strip()
        txt = parts[9]

        if e_cs <= s_cs:
            bad_order += 1
        if max_dur_cs is not None and (s_cs < 0 or e_cs > max_dur_cs):
            oob += 1
        if (e_cs - s_cs) < MIN_DURATION_CS and style != "FX_Draw":
            short_cues.append({"line": ln_no, "style": style, "dur_cs": e_cs - s_cs})
        if txt.count("{") != txt.count("}"):
            bad_braces.append({"line": ln_no, "text": txt[:80]})

        base_style = styles_map.get(style, {"font": "", "bold": False, "italic": False, "alignment": "?"})
        cur_font = base_style["font"]
        cur_bold = bool(base_style["bold"])
        cur_italic = bool(base_style["italic"])
        cur_an = str(base_style.get("alignment", "?"))
        p_scale = 0
        visible_parts: list[str] = []

        for tok in re.split(r"(\{[^}]*\})", txt):
            if not tok:
                continue
            if tok.startswith("{") and tok.endswith("}"):
                cur_font, cur_bold, cur_italic, cur_an, p_scale = apply_override_block(
                    tok[1:-1], base_style, styles_map, cur_font, cur_bold, cur_italic, cur_an, p_scale,
                )
                continue
            if p_scale > 0:
                continue
            visible_parts.append(tok)

        if not visible_parts:
            continue

        if style == "Title_Main":
            title_card_starts_cs.add(s_cs)

        bucket = _classify_overlap_bucket(style, txt, str(base_style.get("alignment", "?")))
        if bucket is not None:
            bucket_spans.setdefault(bucket, {}).setdefault((s_cs, e_cs), ln_no)

        visible = "".join(visible_parts).replace(r"\N", " ").replace(r"\n", " ").replace(r"\h", " ").strip()
        furi_matches = find_furigana_violations(visible)
        if furi_matches:
            furigana_hits.append({"line": ln_no, "style": style, "matches": furi_matches, "text": visible[:80]})
        if ZH_STYLE_GATE_RE.search(style):
            tr = check_zh_simplified_text(visible)
            if tr:
                trad_hits.append({"line": ln_no, "style": style, "chars": sorted(set(tr)), "text": visible[:80]})

    # Same-track Dialogue overlap audit across logical track buckets
    overlaps: list[dict[str, Any]] = []
    for bucket, span_map in sorted(bucket_spans.items()):
        spans = sorted(span_map.keys())
        for i in range(len(spans) - 1):
            a_s, a_e = spans[i]
            b_s, b_e = spans[i + 1]
            if a_e > b_s:
                overlaps.append({
                    "bucket": bucket,
                    "line_a": span_map[(a_s, a_e)],
                    "line_b": span_map[(b_s, b_e)],
                    "overlap_cs": a_e - b_s,
                    "span_a_cs": [a_s, a_e],
                    "span_b_cs": [b_s, b_e],
                })

    vec_total, vec_non_an7, rule10_bad = audit_vector_zero_origin(text)

    # Title-card vs chapter boundary `<0.01s` audit
    card_boundary_status = "SKIP"
    card_boundary_bad: list[dict[str, Any]] = []
    if chapter_boundaries_sec:
        card_boundary_status = "PASS"
        for cs in sorted(title_card_starts_cs):
            card_sec = cs / 100.0
            nearest = min(chapter_boundaries_sec, key=lambda b: abs(b - card_sec))
            drift = abs(nearest - card_sec)
            if drift >= 0.01:
                card_boundary_bad.append({
                    "card_sec": round(card_sec, 3),
                    "nearest_chapter_sec": round(nearest, 3),
                    "drift_sec": round(drift, 4),
                })
        if card_boundary_bad:
            card_boundary_status = "FAIL"

    oob_status = "SKIP" if max_dur_cs is None else ("PASS" if oob == 0 else "FAIL")

    core_ok = (
        has_bom and lf_only == 0 and cr_only == 0 and has_res and has_709 and has_scaled
        and len(malformed) == 0 and bad_order == 0 and len(overlaps) == 0
        and len(short_cues) == 0 and len(bad_braces) == 0 and len(furigana_hits) == 0
        and len(trad_hits) == 0 and len(rule10_bad) == 0
        and (oob == 0 if max_dur_cs is not None else True)
        and len(card_boundary_bad) == 0
    )
    has_skip = (oob_status == "SKIP")
    status = "FAIL" if not core_ok else ("SKIP" if has_skip else "PASS")

    return {
        "status": status,
        "has_utf8_bom": has_bom,
        "pure_crlf": (lf_only == 0 and cr_only == 0),
        "playres_1080p": has_res,
        "ycbcr_tv709": has_709,
        "scaled_border_and_shadow": has_scaled,
        "dialogue_count": dialogues,
        "malformed_dialogues": len(malformed),
        "oob_status": oob_status,
        "oob": oob if max_dur_cs is not None else None,
        "max_dur_cs": max_dur_cs,
        "bad_order": bad_order,
        "same_track_overlaps": len(overlaps),
        "short_under_0_45s": len(short_cues),
        "bad_braces": len(bad_braces),
        "furigana_residue": len(furigana_hits),
        "zh_simplified_hits": len(trad_hits),
        "non_gb2312_zh_hits": len(trad_hits),
        "title_card_boundary_status": card_boundary_status,
        "title_card_boundary_violations": len(card_boundary_bad),
        "rule10_total_vectors": vec_total,
        "rule10_non_an7_vectors": vec_non_an7,
        "NON_ZERO_ORIGIN_NON_AN7_COUNT": len(rule10_bad),
        "samples": {
            "malformed": malformed[:5],
            "overlaps": overlaps[:5],
            "short": short_cues[:5],
            "furigana": furigana_hits[:5],
            "zh_simplified": trad_hits[:5],
            "non_gb2312": trad_hits[:5],
            "title_card_boundary": card_boundary_bad[:5],
            "rule10": rule10_bad[:5],
        },
        "passed": (status == "PASS"),
        "core_passed": core_ok,
    }


def audit_section_5_2_vocal_rms(
    text: str,
    manifest_data: dict[str, Any] | None,
    vocals_dir: Path | None,
    chapters_wav_dir: Path | None = None,
) -> dict[str, Any]:
    """§5.2: Full 20ms separated-vocal RMS audit (hallucinations, >2.0s silence @ -40dB, forbidden zones)."""
    if manifest_data is None or vocals_dir is None or not vocals_dir.exists():
        missing_parts = []
        if manifest_data is None:
            missing_parts.append("--manifest / --proj-dir")
        if vocals_dir is None or not vocals_dir.exists():
            missing_parts.append("--vocals-dir (audio/vocals_16k)")
        return {
            "status": "SKIP",
            "passed": False,
            "reason": f"Missing required inputs for §5.2 vocal RMS audit: {', '.join(missing_parts)}",
        }

    # Collect unique rendered song lyric spans directly from ASS
    lyric_spans: dict[tuple[int, int], dict[str, Any]] = {}
    for ln_no, ln in enumerate(text.splitlines(), 1):
        if not ln.startswith("Dialogue:"):
            continue
        parts = ln[9:].strip().split(",", 9)
        if len(parts) < 10:
            continue
        style = parts[3].strip()
        if not _LYRIC_STYLE_RE.match(style):
            continue
        try:
            s_cs = ass_time_to_cs(parts[1])
            e_cs = ass_time_to_cs(parts[2])
        except Exception:
            continue
        if e_cs <= s_cs:
            continue
        vis = re.sub(r"\{[^}]*\}", "", parts[9]).replace(r"\N", " ").strip()
        if not vis:
            continue
        key = (s_cs, e_cs)
        if key not in lyric_spans or style.lower().endswith("_jp"):
            lyric_spans[key] = {"line": ln_no, "s_sec": s_cs / 100.0, "e_sec": e_cs / 100.0, "style": style, "text": vis[:80]}

    cues_list = [lyric_spans[k] for k in sorted(lyric_spans)]

    # Build song chapters & forbidden zones from manifest
    song_chapters: list[dict[str, Any]] = []
    forbidden_zones: list[dict[str, Any]] = []
    for ch in manifest_data.get("chapters") or []:
        if not isinstance(ch, dict):
            continue
        cid = normalize_chapter_id(ch.get("chapter_id") or ch.get("id") or ch.get("chapter"))
        c_s = float(ch.get("start_sec", ch.get("start", 0.0)))
        c_e = float(ch.get("end_sec", ch.get("end", c_s + float(ch.get("duration_sec", 0.0)))))
        ctype = str(ch.get("type") or "").strip().lower()
        if is_song_chapter(ch):
            song_chapters.append({"chapter_id": cid, "start_sec": c_s, "end_sec": c_e, "type": ctype})
        elif ctype in _FORBIDDEN_CH_TYPES or bool(ch.get("forbidden")) or bool(ch.get("skip")):
            if c_e > c_s:
                forbidden_zones.append({"label": f"{cid}:{ctype or 'forbidden'}", "start_sec": c_s, "end_sec": c_e})
        for fz in ch.get("forbidden_spans") or ch.get("forbidden_zones") or []:
            if isinstance(fz, dict) and "start_sec" in fz and "end_sec" in fz:
                forbidden_zones.append({
                    "label": f"{cid}:{fz.get('label', 'forbidden')}",
                    "start_sec": float(fz["start_sec"]),
                    "end_sec": float(fz["end_sec"]),
                })
    for fz in manifest_data.get("forbidden_zones") or []:
        if isinstance(fz, dict) and "start_sec" in fz and "end_sec" in fz:
            forbidden_zones.append({
                "label": str(fz.get("label", "forbidden")),
                "start_sec": float(fz["start_sec"]),
                "end_sec": float(fz["end_sec"]),
            })

    # 1. Forbidden-zone lyrics check
    forbidden_hits: list[dict[str, Any]] = []
    for cue in cues_list:
        for fz in forbidden_zones:
            ov = min(cue["e_sec"], fz["end_sec"]) - max(cue["s_sec"], fz["start_sec"])
            if ov > 0.20:
                forbidden_hits.append({
                    "line": cue["line"], "zone": fz["label"], "overlap_sec": round(ov, 3),
                    "start_sec": cue["s_sec"], "end_sec": cue["e_sec"], "text": cue["text"],
                })
                break

    # 2. Per-song 20ms vocal RMS check
    silent_hallucinations: list[dict[str, Any]] = []
    lead_gt_2s: list[dict[str, Any]] = []
    trail_gt_2s: list[dict[str, Any]] = []
    internal_gt_2s: list[dict[str, Any]] = []
    missing_wavs: list[str] = []
    songs_audited = 0
    cues_audited = 0

    for ch in song_chapters:
        cid = ch["chapter_id"]
        c_s, c_e = ch["start_sec"], ch["end_sec"]
        ch_cues = [c for c in cues_list if c["e_sec"] > c_s + 0.05 and c["s_sec"] < c_e - 0.05]
        if not ch_cues:
            continue
        voc_wav = find_first_existing([
            vocals_dir / f"{cid}_vocals.wav",
            vocals_dir / f"{cid}.wav",
        ])
        if voc_wav is None:
            missing_wavs.append(cid)
            continue

        voc_y, sr = load_mono_16k(voc_wav)
        times, voc_db = compute_rms_envelope(voc_y, sr=sr, hop_sec=0.02, win_sec=0.04)
        ch_dur = len(voc_y) / float(sr) if len(voc_y) > 0 else max(0.0, c_e - c_s)

        bleed_mask = None
        if chapters_wav_dir is not None and chapters_wav_dir.exists():
            raw_wav = find_first_existing([chapters_wav_dir / f"{cid}.wav", chapters_wav_dir / f"{cid}_raw.wav"])
            if raw_wav is not None:
                raw_y, raw_sr = load_mono_16k(raw_wav)
                _, raw_db = compute_rms_envelope(raw_y, sr=raw_sr, hop_sec=0.02, win_sec=0.04)
                bleed_mask = compute_bleed_mask(voc_db, raw_db)

        songs_audited += 1
        for cue in ch_cues:
            rel_s = max(0.0, cue["s_sec"] - c_s)
            rel_e = min(ch_dur, cue["e_sec"] - c_s)
            if rel_e <= rel_s:
                continue
            cues_audited += 1
            m45 = span_silence_metrics(voc_db, times, rel_s, rel_e, db_thresh=-45.0, bleed_mask=bleed_mask)
            m40 = span_silence_metrics(voc_db, times, rel_s, rel_e, db_thresh=-40.0, bleed_mask=bleed_mask)
            if m45["silent_ratio"] > 0.60 or m45["p90_db"] < -40.0:
                silent_hallucinations.append({
                    "chapter_id": cid, "line": cue["line"], "rel_start": round(rel_s, 2), "rel_end": round(rel_e, 2),
                    "silent_ratio_45db": round(m45["silent_ratio"], 3), "p90_db": round(m45["p90_db"], 1),
                    "text": cue["text"],
                })
            if m40["lead_silent"] > 2.0:
                lead_gt_2s.append({
                    "chapter_id": cid, "line": cue["line"], "lead_silent": round(m40["lead_silent"], 2), "text": cue["text"],
                })
            if m40["trail_silent"] > 2.0:
                trail_gt_2s.append({
                    "chapter_id": cid, "line": cue["line"], "trail_silent": round(m40["trail_silent"], 2), "text": cue["text"],
                })
            if m40["max_internal_gap"] > 2.0:
                internal_gt_2s.append({
                    "chapter_id": cid, "line": cue["line"], "max_internal_gap": round(m40["max_internal_gap"], 2), "text": cue["text"],
                })

    ok = (
        len(missing_wavs) == 0
        and len(silent_hallucinations) == 0
        and len(lead_gt_2s) == 0
        and len(trail_gt_2s) == 0
        and len(internal_gt_2s) == 0
        and len(forbidden_hits) == 0
    )
    return {
        "status": "PASS" if ok else "FAIL",
        "passed": ok,
        "songs_audited": songs_audited,
        "cues_audited": cues_audited,
        "missing_vocal_wavs": missing_wavs,
        "silent_hallucinations_count": len(silent_hallucinations),
        "lead_silence_gt_2s_count": len(lead_gt_2s),
        "trail_silence_gt_2s_count": len(trail_gt_2s),
        "internal_silence_gt_2s_count": len(internal_gt_2s),
        "forbidden_zone_lyrics_count": len(forbidden_hits),
        "samples": {
            "silent_hallucinations": silent_hallucinations[:10],
            "lead_silence_gt_2s": lead_gt_2s[:10],
            "trail_silence_gt_2s": trail_gt_2s[:10],
            "internal_silence_gt_2s": internal_gt_2s[:10],
            "forbidden_zone_lyrics": forbidden_hits[:10],
        },
    }


def auto_pick_centroid_probe(text: str) -> tuple[float, tuple[int, int]] | None:
    """Auto-select a timestamp and y-band covering an active centered divider vector."""
    best_an5: tuple[float, int] | None = None
    best_any: tuple[float, int] | None = None
    for ln in text.splitlines():
        if not ln.startswith("Dialogue:") or "\\p" not in ln:
            continue
        parts = ln[9:].strip().split(",", 9)
        if len(parts) < 10 or parts[3].strip() != "FX_Draw":
            continue
        txt = parts[9]
        if not re.search(r"\\p[1-9]\d*(?![a-zA-Z])", txt):
            continue
        m_pos = _POS_RE.search(txt)
        if not m_pos:
            continue
        px, py = float(m_pos.group(1)), float(m_pos.group(2))
        if not (940.0 <= py <= 1015.0):
            continue
        try:
            s_cs = ass_time_to_cs(parts[1])
            e_cs = ass_time_to_cs(parts[2])
        except Exception:
            continue
        if e_cs - s_cs < MIN_DURATION_CS:
            continue
        # Sample past bloom clip animation (60% into cue)
        sample_ts = round((s_cs + 0.60 * (e_cs - s_cs)) / 100.0, 3)
        is_an5 = bool(re.search(r"\\an5(?![a-zA-Z])", txt))
        if is_an5 and abs(px - 960.0) <= 2.0:
            best_an5 = (sample_ts, int(round(py)))
            break
        if best_any is None and 500.0 <= px <= 965.0:
            best_any = (sample_ts, int(round(py + 10.0)))
    chosen = best_an5 or best_any
    if chosen is None:
        return None
    ts, cy = chosen
    return ts, (max(0, cy - 9), min(1080, cy + 9))


def auto_sample_verify_timestamps(text: str, max_samples: int = 8) -> list[float]:
    """Auto-sample timestamps covering every active `(family, bold, italic)` face in the ASS."""
    styles_map = parse_ass_styles(text)
    face_to_ts: dict[tuple[str, bool, bool], float] = {}
    fallback_ts: list[float] = []

    for ln in text.splitlines():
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
        mid_sec = round((s_cs + e_cs) / 200.0, 3)
        style_name = parts[3].strip()
        base_style = styles_map.get(style_name, {"font": "", "bold": False, "italic": False, "alignment": "?"})
        cur_font = base_style["font"]
        cur_bold = bool(base_style["bold"])
        cur_italic = bool(base_style["italic"])
        cur_an = str(base_style.get("alignment", "?"))
        p_scale = 0

        for tok in re.split(r"(\{[^}]*\})", parts[9]):
            if not tok:
                continue
            if tok.startswith("{") and tok.endswith("}"):
                cur_font, cur_bold, cur_italic, cur_an, p_scale = apply_override_block(
                    tok[1:-1], base_style, styles_map, cur_font, cur_bold, cur_italic, cur_an, p_scale,
                )
                continue
            if p_scale > 0:
                continue
            clean = tok.replace(r"\N", "").replace(r"\n", "").replace(r"\h", "").strip()
            if clean and cur_font:
                key = (cur_font, cur_bold, cur_italic)
                if key not in face_to_ts:
                    face_to_ts[key] = mid_sec
                if len(fallback_ts) < 3:
                    fallback_ts.append(mid_sec)

    chosen: list[float] = []
    for ts in sorted(face_to_ts.values()):
        if all(abs(ts - prev) >= 0.2 for prev in chosen):
            chosen.append(ts)
        if len(chosen) >= max_samples:
            break
    if not chosen:
        chosen = fallback_ts[:1] or [1.0]
    return chosen


def audit_black_canvas_centroid(ass_path: Path, ts: float, y_band: tuple[int, int], tmp_dir: Path) -> dict[str, Any]:
    """Fast 1-frame `setpts` lavfi black-canvas render measuring divider horizontal centroid."""
    work_dir, cleanup_work = _resolve_ffmpeg_safe_dir(tmp_dir)
    try:
        safe_ass = work_dir / "centroid_input.ass"
        shutil.copy2(ass_path, safe_ass)
        ass_esc = _escape_ffmpeg_filter_path(safe_ass)
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=1920x1080:r=1:d=1",
            "-vf", f"setpts=PTS+{ts:.3f}/TB,ass='{ass_esc}'",
            "-frames:v", "1",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, check=True)
        except (subprocess.CalledProcessError, OSError) as exc:
            err_msg = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else str(exc)
            return {"status": "FAIL", "ts": ts, "y_band": list(y_band), "found_pixels": False, "passed": False, "error": err_msg[:400]}
    finally:
        if cleanup_work:
            shutil.rmtree(work_dir, ignore_errors=True)

    expected_bytes = 1920 * 1080 * 3
    if len(res.stdout) < expected_bytes:
        return {
            "status": "FAIL", "ts": ts, "y_band": list(y_band), "found_pixels": False, "passed": False,
            "error": f"Short ffmpeg rgb24 output: got {len(res.stdout)} bytes, expected {expected_bytes}",
        }

    arr = np.frombuffer(res.stdout[:expected_bytes], dtype=np.uint8).reshape(1080, 1920, 3).astype(np.float32)
    band = arr[y_band[0] : y_band[1], :, :].max(axis=2)
    xs = np.flatnonzero(band.max(axis=0) > 25.0)
    if len(xs) == 0:
        return {"status": "FAIL", "ts": ts, "y_band": list(y_band), "found_pixels": False, "passed": False}
    bbox_cx = 0.5 * (float(xs[0]) + float(xs[-1]))
    weights = band.sum(axis=0)
    w_cx = float(np.sum(np.arange(1920) * weights) / max(1e-6, np.sum(weights)))
    ok = abs(bbox_cx - 959.5) <= 2.0 and abs(w_cx - 959.5) <= 2.5
    return {
        "status": "PASS" if ok else "FAIL",
        "ts": ts,
        "y_band": list(y_band),
        "found_pixels": True,
        "bbox_cx": round(bbox_cx, 2),
        "weighted_cx": round(w_cx, 2),
        "drift_px": round(abs(bbox_cx - 959.5), 2),
        "passed": ok,
    }


def audit_ffmpeg_no_fontsdir(
    ass_path: Path,
    video_path: Path | None,
    timestamps: list[float],
    expected_embed_names: set[str],
    embedded_families: set[str],
    tmp_dir: Path,
) -> dict[str, Any]:
    """§5.3: Strict FFmpeg NO-fontsdir verification (all embedded fonts loaded, zero system fallbacks)."""
    work_dir, cleanup_work = _resolve_ffmpeg_safe_dir(tmp_dir)
    try:
        safe_ass = work_dir / "no_fontsdir_input.ass"
        shutil.copy2(ass_path, safe_ass)
        ass_esc = _escape_ffmpeg_filter_path(safe_ass)

        loaded: set[str] = set()
        fontselects: list[str] = []
        bad_lines: list[str] = []

        for ts in timestamps:
            if video_path is not None:
                pre = max(0.0, ts - 3.0)
                cmd = [
                    "ffmpeg", "-hide_banner", "-loglevel", "debug", "-y",
                    "-copyts", "-ss", f"{pre:.3f}", "-i", str(video_path),
                    "-vf", f"ass='{ass_esc}'",
                    "-ss", f"{ts:.3f}", "-frames:v", "1", "-f", "null", "-",
                ]
            else:
                cmd = [
                    "ffmpeg", "-hide_banner", "-loglevel", "debug", "-y",
                    "-f", "lavfi", "-i", "color=c=#101824:s=1920x1080:r=1:d=1",
                    "-vf", f"setpts=PTS+{ts:.3f}/TB,ass='{ass_esc}'",
                    "-frames:v", "1", "-f", "null", "-",
                ]
            try:
                res = run_subprocess_utf8(cmd, capture_output=True, text=True)
            except OSError as exc:
                bad_lines.append(f"ts={ts}: ffmpeg exec error: {exc}")
                continue
            if res.returncode != 0:
                bad_lines.append(f"ts={ts}: rc={res.returncode}")
                continue
            for ln in res.stderr.splitlines():
                m = re.search(r"Fontname:\s*(\S+\.ttf)", ln, re.IGNORECASE)
                if m:
                    loaded.add(m.group(1))
                if "fontselect:" in ln:
                    fs_ln = ln.strip()
                    fontselects.append(fs_ln)
                    # Must match an embedded family/name and never resolve to a Windows/system font file path
                    is_system_path = bool(re.search(r"(?:[A-Za-z]:\\|/usr/|/System/|Windows[/\\]Fonts)", fs_ln, re.IGNORECASE))
                    matches_embedded = any(fam in fs_ln for fam in embedded_families) or any(
                        en in fs_ln for en in expected_embed_names
                    )
                    if is_system_path or not matches_embedded:
                        bad_lines.append(f"NON_EMBEDDED_FONTSELECT: {fs_ln}")
                if _is_ass_ffmpeg_log(ln) and re.search(r"Glyph .* not found|fallback", ln, re.IGNORECASE):
                    bad_lines.append(f"ASS_FALLBACK_OR_MISSING: {ln.strip()}")

        missing_loaded = sorted(expected_embed_names - loaded)
        ok = (
            len(expected_embed_names) > 0
            and len(missing_loaded) == 0
            and len(fontselects) > 0
            and len(bad_lines) == 0
        )
        return {
            "status": "PASS" if ok else "FAIL",
            "mode": "real_video" if video_path is not None else "lavfi_1frame",
            "timestamps": timestamps,
            "expected_embedded_fonts": sorted(expected_embed_names),
            "loaded_embedded_fonts": sorted(loaded),
            "missing_embedded_fonts": missing_loaded,
            "fontselect_count": len(fontselects),
            "fontselect_unique": sorted(set(re.sub(r"^\[.*?\]\s*", "", x) for x in fontselects)),
            "errors_or_fallbacks": bad_lines,
            "passed": ok,
        }
    finally:
        if cleanup_work:
            shutil.rmtree(work_dir, ignore_errors=True)


def main() -> int:
    p = argparse.ArgumentParser(description="Independent Verifier All-in-One Quality Gate for embedded ASS (Fail-Closed).")
    p.add_argument("--ass", type=Path, required=True, help="Final single-file [Fonts]-embedded .ass file.")
    p.add_argument("--proj-dir", type=Path, default=None, help="Concert project dir (auto-resolves manifest, vocals_16k, chapters_16k, probe.json).")
    p.add_argument("--manifest", type=Path, default=None, help="Concert manifest.json path (overrides <proj-dir>/audio/manifest.json).")
    p.add_argument("--vocals-dir", type=Path, default=None, help="Directory containing chXX_vocals.wav (overrides <proj-dir>/audio/vocals_16k).")
    p.add_argument("--probe", type=Path, default=None, help="ffprobe JSON path (for master duration & <0.01s chapter boundaries).")
    p.add_argument("--video", type=Path, default=None, help="Optional real MKV video (uses fast 1-frame lavfi when omitted).")
    p.add_argument("--max-dur", type=float, default=None, help="Master video duration in seconds (auto-derived from --probe / --manifest when omitted).")
    p.add_argument("--verify-ts", type=float, nargs="+", default=None, help="Optional FFmpeg verify timestamps (auto-sampled to cover all active font faces when omitted).")
    p.add_argument("--centroid-ts", type=float, default=None, help="Optional timestamp with centered divider (auto-picked from ASS when omitted).")
    p.add_argument("--centroid-y-band", type=int, nargs=2, default=None, help="Optional [y0, y1] pixel band for centroid check.")
    p.add_argument("--allow-skip", action="store_true", help="Allow SKIP sections (e.g. missing vocals/max-dur) without failing exit code.")
    p.add_argument("--out-report", type=Path, default=None, help="Output verification report JSON path.")
    args = p.parse_args()

    env_map = setup_d_drive_env(args.proj_dir)

    # Resolve optional project artifacts
    manifest_data: dict[str, Any] | None = None
    manifest_path: Path | None = None
    if args.manifest is not None:
        manifest_data = read_json(args.manifest)
        manifest_path = args.manifest
    elif args.proj_dir is not None:
        try:
            manifest_data, manifest_path = load_manifest(args.proj_dir)
        except FileNotFoundError:
            manifest_data = None

    probe_path = find_first_existing([
        args.probe,
        (args.proj_dir / "audio" / "probe.json") if args.proj_dir else None,
        (args.proj_dir / "probe.json") if args.proj_dir else None,
    ])
    probe_data = read_json(probe_path) if probe_path else None

    vocals_dir = args.vocals_dir
    if vocals_dir is None and args.proj_dir is not None:
        cand_v = args.proj_dir / "audio" / "vocals_16k"
        if cand_v.exists():
            vocals_dir = cand_v

    chapters_wav_dir = None
    if args.proj_dir is not None and (args.proj_dir / "audio" / "chapters_16k").exists():
        chapters_wav_dir = args.proj_dir / "audio" / "chapters_16k"
    elif vocals_dir is not None and (vocals_dir.parent / "chapters_16k").exists():
        chapters_wav_dir = vocals_dir.parent / "chapters_16k"

    max_dur = args.max_dur
    if max_dur is None and isinstance(probe_data, dict):
        d = probe_data.get("format", {}).get("duration")
        if d is not None:
            max_dur = float(d)
    if max_dur is None and isinstance(manifest_data, dict):
        for k in ("master_duration_sec", "format_duration_sec", "duration_sec"):
            if manifest_data.get(k) is not None:
                max_dur = float(manifest_data[k])
                break

    ch_bounds = _extract_chapter_boundaries_sec(probe_data, manifest_data)

    with tempfile.TemporaryDirectory(prefix="verify_gates_", dir=env_map["TMPDIR"]) as tmp_str:
        tmp_dir = Path(tmp_str)
        raw_bytes = args.ass.read_bytes()
        text = raw_bytes.decode("utf-8-sig")

        s51 = audit_section_5_1_and_rule10(args.ass, max_dur, ch_bounds or None)
        s54 = audit_embedded_fonts_and_cmap(text, tmp_dir)
        s52 = audit_section_5_2_vocal_rms(text, manifest_data, vocals_dir, chapters_wav_dir)

        # Rule #10 black-canvas centroid check (auto-pick centered divider if --centroid-ts omitted)
        if args.centroid_ts is not None:
            y_band = tuple(args.centroid_y_band) if args.centroid_y_band else (958, 988)
            centroid = audit_black_canvas_centroid(args.ass, args.centroid_ts, y_band, tmp_dir)
        else:
            auto_c = auto_pick_centroid_probe(text)
            if auto_c is not None:
                c_ts, auto_yb = auto_c
                y_band = tuple(args.centroid_y_band) if args.centroid_y_band else auto_yb
                centroid = audit_black_canvas_centroid(args.ass, c_ts, y_band, tmp_dir)
            else:
                centroid = {"status": "SKIP", "passed": False, "reason": "No centered divider vector found in ASS"}

        # §5.3 FFmpeg NO-fontsdir check (always runs via --video or fast 1-frame lavfi when [Fonts] decoded)
        expected_embed = set(s54.get("expected_embed_names") or [])
        embedded_fams = set(s54.get("embedded_families") or [])
        if expected_embed:
            verify_ts = args.verify_ts if args.verify_ts else auto_sample_verify_timestamps(text)
            ff = audit_ffmpeg_no_fontsdir(args.ass, args.video, verify_ts, expected_embed, embedded_fams, tmp_dir)
        else:
            ff = {"status": "FAIL", "passed": False, "error": "Cannot run §5.3: no embedded [Fonts] decoded in §5.4"}

        def _sec_ok(sec: dict[str, Any]) -> bool:
            st = sec.get("status")
            if st == "PASS":
                return True
            if st == "SKIP":
                return bool(args.allow_skip)
            return False

        # For s51, distinguish hard FAIL vs OOB-only SKIP
        s51_ok = s51["core_passed"] and (s51["oob_status"] == "PASS" or bool(args.allow_skip))
        skipped_sections = [
            name for name, st in [
                ("section_5_1_oob", s51["oob_status"]),
                ("section_5_1_title_card_boundary", s51["title_card_boundary_status"]),
                ("section_5_2_vocal_rms", s52["status"]),
                ("rule10_centroid", centroid["status"]),
                ("section_5_3_ffmpeg_no_fontsdir", ff["status"]),
            ] if st == "SKIP"
        ]
        # Note: title_card_boundary SKIP is informational when no probe/manifest has chapters,
        # whereas missing max_dur (OOB) and missing §5.2 vocal RMS fail closed unless --allow-skip!
        all_ok = s51_ok and _sec_ok(s54) and _sec_ok(s52) and _sec_ok(centroid) and _sec_ok(ff)

        report = {
            "ass": str(args.ass),
            "bytes": len(raw_bytes),
            "sha256": hashlib.sha256(raw_bytes).hexdigest().upper(),
            "allow_skip": bool(args.allow_skip),
            "skipped_sections": skipped_sections,
            "all_passed": all_ok,
            "section_5_1_and_rule10": s51,
            "section_5_2_vocal_rms": s52,
            "section_5_4_fonts_and_cmap": s54,
            "rule10_centroid": centroid,
            "section_5_3_ffmpeg_no_fontsdir": ff,
        }
        if args.out_report:
            atomic_write_json(args.out_report, report)

        print(
            f"[verify_ass_gates] ALL_PASSED={all_ok} (allow_skip={args.allow_skip}) | "
            f"§5.1+R10={s51['status']} (ov={s51['same_track_overlaps']}, oob={s51['oob_status']}, R10={s51['NON_ZERO_ORIGIN_NON_AN7_COUNT']}) | "
            f"§5.2_rms={s52['status']} | "
            f"§5.4_fonts={s54['status']} (chars={s54.get('total_chars_checked', 0):,}, missing={s54.get('missing_glyphs_count', -1)}) | "
            f"centroid={centroid.get('bbox_cx', centroid['status'])} | "
            f"no_fontsdir={ff['status']}",
            flush=True,
        )
        return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
