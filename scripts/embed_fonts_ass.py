#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Unified Single-File [Fonts]-Embedded ASS Font Subsetter & Packager (Rules #5, #8, #10, #11).

Reads font face & prefix specs directly from `library/themes/<band>.json` (`--theme`) AND preserves
legacy `--preset` flags (`ras_a`, `ave_a`, `mygo_a`, `roselia_a`, `togetoge_a`). Requires an explicit
`--theme` or `--preset` (fail-closed; never silently defaults to another band).

Guarantees:
  - Rejects already-embedded `.ass` inputs containing `[Fonts]` (idempotency guard).
  - Rejects any `Style:` or inline `\fn` referencing an unbundled font family (no silent collapse).
  - Rule #5: Strictly rejects Variable Fonts (any font containing OpenType `fvar` table).
  - Rule #11: Unpacks Windows `.ttc` collections via `fontTools.ttLib.TTCollection` to standalone `.ttf`
    before subsetting & embedding (asserts header != b'ttcf').
  - Multi-face family support preserving active `\b`/`\i` state across auto-wrapped fallback runs.
  - Preserves `U+00A0` (`\h` hard space) alongside `U+0020` in font subsetting.
  - Subsets via `fontTools.subset` in a D:-drive temporary staging dir (cleaned immediately) +
    6-bit `+33` ASS UUencode with byte-for-byte round-trip check.
  - Rule #10: Verifies `NON_ZERO_ORIGIN_NON_AN7_COUNT == 0` on final embedded `.ass`.
  - Rule #8: UTF-8 with BOM + 100% pure CRLF, committed atomically ONLY after all gates pass.
  - Optional `--verify-ffmpeg`: fast 1-frame `setpts` lavfi (or real MKV) WITHOUT `:fontsdir`,
    auto-sampling timestamps to cover every active font face when `--verify-ts` is omitted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any

from fontTools.subset import Options, Subsetter, load_font, save_font
from fontTools.ttLib import TTCollection, TTFont

from ass_core import (
    WIN_FONTS_DIR,
    ZERO_WIDTH_CODEPOINTS,
    apply_override_block,
    ass_time_to_cs,
    ass_uu_decode,
    ass_uu_encode,
    audit_vector_zero_origin,
    load_theme,
    parse_ass_styles,
)
from lcs_common import TOOL_ROOT, atomic_write_json, run_subprocess_utf8, setup_d_drive_env

LEGACY_PRESETS: dict[str, str] = {
    "ras_a": "raise_a_suilen",
    "ave_a": "ave_mujica",
    "mygo_a": "mygo",
    "roselia_a": "roselia",
    "togetoge_a": "togenashi_togeari",
}

_FONTS_SECTION_RE = re.compile(r"^\s*\[Fonts\]\s*$", re.IGNORECASE | re.MULTILINE)
_INLINE_FN_RE = re.compile(r"\\fn([^\\})]*)")


def _is_ass_ffmpeg_log(line: str) -> bool:
    return ("Parsed_ass" in line) or ("[ass" in line) or ("libass" in line.lower())


def _escape_ffmpeg_filter_path(p: Path) -> str:
    return str(p.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", r"\'")


def assert_not_already_embedded(ass_text: str) -> None:
    """Fail closed if input `.ass` already contains a `[Fonts]` section."""
    if _FONTS_SECTION_RE.search(ass_text):
        raise ValueError(
            "Input .ass already contains [Fonts]; re-run from the unembedded .ass output of build_ass_unified.py"
        )


def build_specs_from_theme(theme: dict[str, Any], custom_prefix: str | None = None) -> tuple[str, list[dict[str, Any]]]:
    pfx = (custom_prefix or theme["fonts"]["prefix"]).strip()
    specs: list[dict[str, Any]] = []
    for f in theme["fonts"]["faces"]:
        fam = f"{pfx}_{f['suffix']}"
        sub = f.get("subfamily", "Regular")
        ps_sub = sub.replace(" ", "")
        btag = str(f.get("bold_tag", "\\b0"))
        sub_l = sub.lower()
        specs.append({
            "orig_family": f["orig_family"],
            "ttf_name": f["ttf_name"],
            "win_src": f["win_src"],
            "ttc_idx": f.get("ttc_idx"),
            "embed_name": f"{pfx}_{f['embed_suffix']}",
            "family": fam,
            "subfamily": sub,
            "full": f"{fam} {sub}" if sub != "Regular" else fam,
            "ps": f"{fam}-{ps_sub}" if sub != "Regular" else fam,
            "bold_tag": btag,
            "is_bold": ("bold" in sub_l) or ("\\b1" in btag),
            "is_italic": ("italic" in sub_l) or ("oblique" in sub_l) or ("\\i1" in btag),
            "primary_for_family": bool(f.get("primary_for_family", False)),
        })
    return pfx, specs


def ensure_extracted_ttfs(
    specs: list[dict[str, Any]],
    src_fonts_dir: Path,
    win_fonts: Path = WIN_FONTS_DIR,
) -> dict[str, tuple[Path, set[int]]]:
    """Return mapping ``ttf_name -> (standalone_ttf_path, cmap_codepoints)``."""
    src_fonts_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, tuple[Path, set[int]]] = {}
    for spec in specs:
        ttf_name = spec["ttf_name"]
        if ttf_name in result:
            continue
        p = src_fonts_dir / ttf_name
        if not p.exists():
            src = win_fonts / spec["win_src"]
            if not src.exists():
                raise FileNotFoundError(f"Missing Windows static font: {src}")
            if spec["ttc_idx"] is not None:
                ttc = TTCollection(str(src))
                ttc.fonts[int(spec["ttc_idx"])].save(str(p))
                ttc.close()
            else:
                shutil.copy2(src, p)
        if p.read_bytes()[:4] == b"ttcf":
            raise RuntimeError(f"RULE #11 VIOLATION: {p} is a .ttc collection, not a standalone .ttf!")
        tf = TTFont(str(p))
        if "fvar" in tf:
            tf.close()
            raise RuntimeError(f"RULE #5 VIOLATION: Variable font prohibited: {p}")
        result[ttf_name] = (p, set((tf.getBestCmap() or {}).keys()))
        tf.close()
    return result


def auto_wrap_and_collect_glyphs(
    ass_text: str,
    specs: list[dict[str, Any]],
    ttf_cmaps: dict[str, set[int]],
) -> tuple[str, dict[str, set[int]], list[dict[str, Any]]]:
    """Audit every visible glyph against bundled face cmaps, auto-wrapping missing runs while preserving \\b/\\i."""
    assert_not_already_embedded(ass_text)

    fam_order: list[str] = []
    fam_primary: dict[str, dict[str, Any]] = {}
    fam_cmaps: dict[str, set[int]] = {}
    face_cmaps: dict[tuple[str, bool, bool], set[int]] = {}

    for s in specs:
        fam = s["orig_family"]
        cmap = set(ttf_cmaps[s["ttf_name"]])
        face_cmaps[(fam, bool(s["is_bold"]), bool(s["is_italic"]))] = cmap
        if fam not in fam_primary:
            fam_order.append(fam)
            fam_primary[fam] = s
            fam_cmaps[fam] = set(cmap)
        else:
            if s.get("primary_for_family"):
                fam_primary[fam] = s
            fam_cmaps[fam] &= cmap

    def _active_cmap(fam: str, bold: bool, italic: bool) -> set[int]:
        for key in ((fam, bold, italic), (fam, bold, False), (fam, False, italic), (fam, False, False)):
            if key in face_cmaps:
                return face_cmaps[key]
        return fam_cmaps[fam]

    styles_map = parse_ass_styles(ass_text)
    for st_name, st_info in styles_map.items():
        st_font = st_info["font"]
        if st_font not in fam_primary:
            raise ValueError(
                f"Style {st_name!r} references unbundled font {st_font!r}; "
                f"bundled families for this theme: {sorted(fam_primary)}"
            )

    used: dict[str, set[int]] = defaultdict(set)
    auto_wrapped: list[dict[str, Any]] = []
    out_lines: list[str] = []

    for ln_no, ln in enumerate(ass_text.splitlines(), 1):
        if not ln.startswith("Dialogue:"):
            out_lines.append(ln)
            continue
        parts = ln.split(",", 9)
        if len(parts) < 10:
            raise ValueError(f"Line {ln_no}: malformed Dialogue line (<10 fields)")
        style_name = parts[3].strip()
        base_style = styles_map.get(style_name)
        if base_style is None:
            raise ValueError(f"Line {ln_no}: Dialogue references undefined Style {style_name!r}")

        cur_font = base_style["font"]
        cur_bold = bool(base_style["bold"])
        cur_italic = bool(base_style["italic"])
        cur_an = str(base_style.get("alignment", "?"))
        p_scale = 0
        rebuilt: list[str] = []

        for tok in re.split(r"(\{[^}]*\})", parts[9]):
            if not tok:
                continue
            if tok.startswith("{") and tok.endswith("}"):
                # Validate any explicit non-empty \fn inside this override block strictly against fam_primary
                for m_fn in _INLINE_FN_RE.finditer(tok[1:-1]):
                    fv = m_fn.group(1).strip()
                    if fv and fv not in fam_primary:
                        raise ValueError(
                            f"Line {ln_no}: inline \\fn references unbundled font {fv!r}; "
                            f"bundled families: {sorted(fam_primary)}"
                        )
                cur_font, cur_bold, cur_italic, cur_an, p_scale = apply_override_block(
                    tok[1:-1], base_style, styles_map, cur_font, cur_bold, cur_italic, cur_an, p_scale,
                )
                if cur_font not in fam_primary:
                    raise ValueError(
                        f"Line {ln_no}: active font {cur_font!r} is not bundled in this theme: {sorted(fam_primary)}"
                    )
                rebuilt.append(tok)
                continue

            if p_scale > 0:
                rebuilt.append(tok)
                continue

            cur_cmap = _active_cmap(cur_font, cur_bold, cur_italic)
            restore_tags = f"\\fn{cur_font}" + ("\\b1" if cur_bold else "\\b0") + ("\\i1" if cur_italic else "\\i0")
            i, n = 0, len(tok)
            buf: list[str] = []
            active_fb: str | None = None

            def _close_fb() -> None:
                nonlocal active_fb
                if active_fb is not None:
                    buf.append(f"{{{restore_tags}}}")
                    active_fb = None

            while i < n:
                if tok[i] == "\\" and i + 1 < n and tok[i + 1] in ("N", "n", "h"):
                    if tok[i + 1] == "h":
                        used[active_fb or cur_font].add(0x00A0)
                    buf.append(tok[i : i + 2])
                    i += 2
                    continue
                ch = tok[i]
                cp = ord(ch)
                if cp <= 0x20 or cp in ZERO_WIDTH_CODEPOINTS:
                    buf.append(ch)
                    i += 1
                    continue
                if cp in cur_cmap:
                    _close_fb()
                    used[cur_font].add(cp)
                    buf.append(ch)
                    i += 1
                    continue
                fb_fam = next(
                    (c for c in fam_order if c != cur_font and cp in _active_cmap(c, cur_bold, cur_italic)),
                    None,
                )
                if fb_fam is None:
                    fb_fam = next((c for c in fam_order if c != cur_font and cp in fam_cmaps[c]), None)
                if fb_fam is None:
                    raise RuntimeError(f"Line {ln_no}: glyph {ch!r} (U+{cp:04X}) missing from ALL bundled fonts!")
                used[fb_fam].add(cp)
                if active_fb != fb_fam:
                    fb_s = fam_primary[fb_fam]
                    fb_it = "\\i1" if cur_italic else "\\i0"
                    buf.append(f"{{\\fn{fb_fam}{fb_s['bold_tag']}{fb_it}}}")
                    active_fb = fb_fam
                buf.append(ch)
                auto_wrapped.append({"line": ln_no, "char": ch, "cp": f"U+{cp:04X}", "from": cur_font, "to": fb_fam})
                i += 1
            _close_fb()
            rebuilt.append("".join(buf))
        parts[9] = "".join(rebuilt)
        out_lines.append(",".join(parts))

    return "\n".join(out_lines) + "\n", dict(used), auto_wrapped


def subset_and_rename(src_ttf: Path, out_ttf: Path, spec: dict[str, Any], codepoints: set[int]) -> None:
    opts = Options()
    opts.layout_features = ["kern", "liga", "ccmp", "locl", "mark", "mkmk", "calt"]
    opts.hinting = True
    opts.notdef_outline = True
    opts.legacy_kern = True
    opts.glyph_names = False

    font = load_font(str(src_ttf), opts)
    subsetter = Subsetter(options=opts)
    subsetter.populate(unicodes=codepoints | {0x20, 0x00A0})
    subsetter.subset(font)

    nt = font["name"]
    nt.names = [r for r in nt.names if r.nameID not in {1, 2, 3, 4, 6, 16, 17, 18, 21, 22}]
    for nid, val in [
        (1, spec["family"]),
        (2, spec["subfamily"]),
        (3, f"{spec['ps']}-Sub"),
        (4, spec["full"]),
        (6, spec["ps"]),
        (16, spec["family"]),
        (17, spec["subfamily"]),
    ]:
        nt.setName(val, nid, 3, 1, 0x0409)
        nt.setName(val, nid, 1, 0, 0)
    save_font(font, str(out_ttf), opts)
    font.close()


def rewrite_ass_font_names(ass_text: str, font_map: dict[str, str]) -> str:
    """Rewrite font family names strictly inside `Style:` Fontname column and `{...}` `\\fn` overrides."""
    out_lines: list[str] = []
    font_col = 1
    in_styles = False

    def _repl_fn(m: re.Match[str]) -> str:
        raw = m.group(1)
        key = raw.strip()
        if not key:
            return r"\fn"
        return f"\\fn{font_map.get(key, key)}"

    for ln in ass_text.splitlines():
        st = ln.strip()
        if st.startswith("[") and st.endswith("]"):
            in_styles = st.lower() in ("[v4+ styles]", "[v4 styles]")
            out_lines.append(ln)
            continue
        if in_styles and st.lower().startswith("format:"):
            cols = [c.strip().lower() for c in st.split(":", 1)[1].split(",")]
            if "fontname" in cols:
                font_col = cols.index("fontname")
            out_lines.append(ln)
            continue
        if ln.startswith("Style:"):
            prefix, rest = ln[:6], ln[6:]
            lead_ws = " " if rest.startswith(" ") else ""
            parts = rest.lstrip().split(",")
            if font_col < len(parts):
                orig = parts[font_col].strip()
                if orig in font_map:
                    parts[font_col] = font_map[orig]
            out_lines.append(f"{prefix}{lead_ws}" + ",".join(parts))
        elif ln.startswith("Dialogue:"):
            parts = ln.split(",", 9)
            if len(parts) == 10:
                rebuilt = []
                for tok in re.split(r"(\{[^}]*\})", parts[9]):
                    if tok.startswith("{") and tok.endswith("}"):
                        rebuilt.append("{" + _INLINE_FN_RE.sub(_repl_fn, tok[1:-1]) + "}")
                    else:
                        rebuilt.append(tok)
                parts[9] = "".join(rebuilt)
                out_lines.append(",".join(parts))
            else:
                out_lines.append(ln)
        else:
            out_lines.append(ln)
    return "\n".join(out_lines) + "\n"


def verify_no_leftover_orig_fonts(rewritten_ass: str, orig_families: set[str]) -> list[str]:
    """Verify no original font names remain in `Style:` Fontname columns or `{...}` `\\fn` tags."""
    leftovers: list[str] = []
    styles_map = parse_ass_styles(rewritten_ass)
    for st_name, st_info in styles_map.items():
        if st_info["font"] in orig_families:
            leftovers.append(f"Style:{st_name} -> {st_info['font']}")
    for ln_no, ln in enumerate(rewritten_ass.splitlines(), 1):
        if not ln.startswith("Dialogue:"):
            continue
        parts = ln.split(",", 9)
        if len(parts) < 10:
            continue
        for tok in re.split(r"(\{[^}]*\})", parts[9]):
            if tok.startswith("{") and tok.endswith("}"):
                for m_fn in _INLINE_FN_RE.finditer(tok[1:-1]):
                    fv = m_fn.group(1).strip()
                    if fv and fv in orig_families:
                        leftovers.append(f"Line {ln_no} \\fn{fv}")
    return leftovers


def auto_sample_verify_timestamps(ass_text: str, max_samples: int = 8) -> list[float]:
    """Auto-sample timestamps from ASS events covering every active `(family, bold, italic)` face."""
    styles_map = parse_ass_styles(ass_text)
    face_to_ts: dict[tuple[str, bool, bool], float] = {}
    fallback_ts: list[float] = []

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


def verify_ffmpeg_no_fontsdir(
    ass_path: Path,
    video_path: Path | None,
    timestamps: list[float],
    expected_embed_names: set[str],
    prefix: str,
    tmp_dir: Path | None = None,
) -> dict[str, Any]:
    """Run fast 1-frame ffmpeg render WITHOUT `:fontsdir` to prove 100% embedded `[Fonts]` loading."""
    need_clean_dir = tmp_dir is None or ("'" in str(tmp_dir.resolve()))
    if need_clean_dir:
        safe_base = TOOL_ROOT / "tmp"
        safe_base.mkdir(parents=True, exist_ok=True)
        work_dir = Path(tempfile.mkdtemp(prefix="ff_verify_", dir=str(safe_base)))
    else:
        work_dir = tmp_dir
    try:
        # Stage a clean ASCII copy with zero apostrophes/brackets so ffmpeg filtergraph never breaks
        safe_ass = work_dir / "verify_input.ass"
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
                # 1-frame lavfi canvas time-shifted via setpts (instant at any concert timestamp!)
                cmd = [
                    "ffmpeg", "-hide_banner", "-loglevel", "debug", "-y",
                    "-f", "lavfi", "-i", "color=c=#101824:s=1920x1080:r=1:d=1",
                    "-vf", f"setpts=PTS+{ts:.3f}/TB,ass='{ass_esc}'",
                    "-frames:v", "1", "-f", "null", "-",
                ]
            res = run_subprocess_utf8(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                bad_lines.append(f"ts={ts}: ffmpeg rc={res.returncode}")
                continue
            for ln in res.stderr.splitlines():
                m_fn = re.search(r"Fontname:\s*(\S+\.ttf)", ln, re.IGNORECASE)
                if m_fn:
                    loaded.add(m_fn.group(1))
                if "fontselect:" in ln:
                    fontselects.append(ln.strip())
                    if f"{prefix}_" not in ln:
                        bad_lines.append(f"NON_EMBEDDED_FONTSELECT: {ln.strip()}")
                if _is_ass_ffmpeg_log(ln) and re.search(r"Glyph .* not found|fallback", ln, re.IGNORECASE):
                    bad_lines.append(f"FALLBACK_OR_MISSING: {ln.strip()}")

        return {
            "timestamps": timestamps,
            "loaded_embedded_fonts": sorted(loaded),
            "expected_embedded_fonts": sorted(expected_embed_names),
            "fontselect_unique": sorted(set(re.sub(r"^\[.*?\]\s*", "", x) for x in fontselects)),
            "errors_or_fallbacks": bad_lines,
            "passed": (expected_embed_names.issubset(loaded) and len(fontselects) > 0 and len(bad_lines) == 0),
        }
    finally:
        if need_clean_dir:
            shutil.rmtree(work_dir, ignore_errors=True)


def main() -> int:
    p = argparse.ArgumentParser(description="Unified Multi-Band static TTF subsetter & [Fonts] UUencode packager.")
    p.add_argument("--src-ass", type=Path, required=True, help="Raw pre-subset .ass file (must not contain [Fonts]).")
    p.add_argument("--out-ass", type=Path, required=True, help="Final single-file [Fonts]-embedded .ass output.")
    p.add_argument("--theme", type=str, default=None, help="Band name/alias or theme JSON path (required unless --preset is given).")
    p.add_argument("--preset", choices=sorted(LEGACY_PRESETS.keys()), default=None, help="Legacy preset alias (ras_a|ave_a|mygo_a|roselia_a|togetoge_a).")
    p.add_argument("--font-prefix", type=str, default=None, help="Override renamed font family prefix (e.g. RSW, AM, MYGO, ROS, TGTG).")
    p.add_argument("--src-fonts-dir", type=Path, default=None, help="Cache dir for standalone .ttf sources.")
    p.add_argument("--tmp-dir", type=Path, default=None, help="Temporary D: drive staging directory.")
    p.add_argument("--report-json", type=Path, default=None)
    p.add_argument("--verify-ffmpeg", action="store_true")
    p.add_argument("--video", type=Path, default=None, help="Optional real MKV video (uses fast 1-frame lavfi canvas if omitted).")
    p.add_argument("--verify-ts", type=float, nargs="+", default=None, help="Optional verify timestamps (auto-sampled to cover every active font face when omitted).")
    args = p.parse_args()

    if not args.theme and not args.preset:
        p.error("Must explicitly specify --theme <band|theme.json> or --preset <legacy_preset> (no implicit default).")

    theme_key = args.theme if args.theme else LEGACY_PRESETS[args.preset]
    theme = load_theme(theme_key)
    prefix, specs = build_specs_from_theme(theme, args.font_prefix)
    font_map = {s["orig_family"]: s["family"] for s in specs}

    env_map = setup_d_drive_env()
    auto_tmp = args.tmp_dir is None
    if auto_tmp:
        tmp_base = Path(tempfile.mkdtemp(prefix="font_subset_", dir=env_map["TMPDIR"]))
    else:
        tmp_base = args.tmp_dir.resolve()
        tmp_base.mkdir(parents=True, exist_ok=True)
        setup_d_drive_env(extra={"TEMP": str(tmp_base), "TMP": str(tmp_base), "TMPDIR": str(tmp_base)})

    try:
        # Accept UTF-8 with or without BOM cleanly on input; output always enforces UTF-8 BOM + pure CRLF
        raw_bytes = args.src_ass.read_bytes()
        ass_text = raw_bytes.decode("utf-8-sig")
        assert_not_already_embedded(ass_text)

        src_fonts_dir = args.src_fonts_dir.resolve() if args.src_fonts_dir else (tmp_base / "extracted_src_ttf")
        extracted = ensure_extracted_ttfs(specs, src_fonts_dir)
        ttf_cmaps = {ttf: pair[1] for ttf, pair in extracted.items()}

        wrapped_ass, used_chars, auto_wrapped = auto_wrap_and_collect_glyphs(ass_text, specs, ttf_cmaps)

        staging = Path(tempfile.mkdtemp(prefix="subset_", dir=str(tmp_base)))
        fonts_section_lines = ["", "[Fonts]"]
        font_stats: list[dict[str, Any]] = []
        total_orig, total_sub = 0, 0

        for spec in specs:
            orig_fam = spec["orig_family"]
            src_ttf, face_cmap = extracted[spec["ttf_name"]]
            out_ttf = staging / spec["embed_name"]
            cps = (used_chars.get(orig_fam, set()) | {0x20, 0x00A0}) & face_cmap
            if not cps:
                cps = {0x20} & face_cmap
            subset_and_rename(src_ttf, out_ttf, spec, cps)

            orig_sz = src_ttf.stat().st_size
            sub_bytes = out_ttf.read_bytes()
            sub_sz = len(sub_bytes)
            total_orig += orig_sz
            total_sub += sub_sz

            enc_lines = ass_uu_encode(sub_bytes)
            if ass_uu_decode(enc_lines) != sub_bytes:
                raise RuntimeError(f"UUencode round-trip mismatch for {spec['embed_name']}")
            fonts_section_lines.append(f"fontname: {spec['embed_name']}")
            fonts_section_lines.extend(enc_lines)
            font_stats.append({
                "orig_family": orig_fam,
                "renamed_family": spec["family"],
                "subfamily": spec["subfamily"],
                "embed_name": spec["embed_name"],
                "unique_glyphs": len(cps),
                "orig_bytes": orig_sz,
                "subset_bytes": sub_sz,
                "uu_lines": len(enc_lines),
            })
            pct_str = f"{(sub_sz / orig_sz * 100.0):4.2f}%" if orig_sz > 0 else "N/A"
            print(
                f"[embed_fonts] {spec['ttf_name']:13s} -> {spec['embed_name']:24s} | "
                f"glyphs={len(cps):4d} | {orig_sz/1024/1024:5.2f} MB -> {sub_sz/1024:6.1f} KB ({pct_str})",
                flush=True,
            )

        rewritten = rewrite_ass_font_names(wrapped_ass, font_map)
        leftovers = verify_no_leftover_orig_fonts(rewritten, set(font_map.keys()))
        if leftovers:
            raise RuntimeError(f"Leftover unrenamed original font references: {leftovers[:10]}")

        emb_text = (rewritten + "\r\n".join(fonts_section_lines) + "\r\n").replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")
        emb_bytes = b"\xef\xbb\xbf" + emb_text.encode("utf-8")
        if not emb_bytes.startswith(b"\xef\xbb\xbf"):
            raise RuntimeError("UTF-8 BOM check failed on embedded ASS payload")
        stripped = emb_bytes.replace(b"\r\n", b"")
        if b"\n" in stripped or b"\r" in stripped:
            raise RuntimeError("Pure CRLF check failed on embedded ASS payload")

        _, _, r10_bad = audit_vector_zero_origin(emb_text)
        if r10_bad:
            raise RuntimeError(
                f"RULE #10 FAILED post-embed: NON_ZERO_ORIGIN_NON_AN7_COUNT={len(r10_bad)} samples={r10_bad[:5]}"
            )

        staged_ass = staging / "staged_embedded.ass"
        staged_ass.write_bytes(emb_bytes)

        verify_res = None
        if args.verify_ffmpeg:
            verify_ts = args.verify_ts if args.verify_ts else auto_sample_verify_timestamps(rewritten)
            expected_names = {s["embed_name"] for s in specs}
            verify_res = verify_ffmpeg_no_fontsdir(staged_ass, args.video, verify_ts, expected_names, prefix, tmp_dir=staging)
            print(
                f"[embed_fonts] FFmpeg NO-fontsdir verify: passed={verify_res['passed']} | "
                f"ts={verify_ts} | loaded={verify_res['loaded_embedded_fonts']}",
                flush=True,
            )
            if not verify_res["passed"]:
                raise RuntimeError(
                    f"FFmpeg NO-fontsdir verification FAILED:\n{json.dumps(verify_res, ensure_ascii=False, indent=2)}"
                )

        # Atomic commit to args.out_ass ONLY after every gate & optional FFmpeg check has passed
        args.out_ass.parent.mkdir(parents=True, exist_ok=True)
        out_tmp = args.out_ass.parent / f".{args.out_ass.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            out_tmp.write_bytes(emb_bytes)
            os.replace(out_tmp, args.out_ass)
        except BaseException:
            try:
                out_tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        sha_emb = hashlib.sha256(emb_bytes).hexdigest().upper()
        red_pct = round((1.0 - total_sub / total_orig) * 100.0, 2) if total_orig > 0 else 0.0
        print(
            f"[embed_fonts] TOTAL [{theme['band']}]: {total_orig/1024/1024:.2f} MB -> {total_sub/1024/1024:.2f} MB "
            f"({red_pct:.1f}% reduction) | auto_wrapped={len(auto_wrapped)} | Rule#10=0 | "
            f"{args.out_ass.name} ({len(emb_bytes):,} B) SHA256={sha_emb[:16]}...",
            flush=True,
        )

        if args.report_json:
            rep = {
                "band": theme["band"],
                "src_ass": str(args.src_ass),
                "out_ass": str(args.out_ass),
                "embedded_bytes": len(emb_bytes),
                "sha256": sha_emb,
                "pure_crlf": True,
                "utf8_bom": True,
                "rule10_non_zero_origin_non_an7": len(r10_bad),
                "total_orig_bytes": total_orig,
                "total_subset_bytes": total_sub,
                "reduction_pct": red_pct,
                "fonts": font_stats,
                "auto_wrapped_count": len(auto_wrapped),
                "ffmpeg_no_fontsdir_verify": verify_res,
            }
            atomic_write_json(args.report_json, rep)

        return 0
    finally:
        if auto_tmp:
            shutil.rmtree(tmp_base, ignore_errors=True)
        elif args.src_fonts_dir is None:
            shutil.rmtree(tmp_base / "extracted_src_ttf", ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
