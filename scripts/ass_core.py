#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Shared Core Library for Unified Multi-Band ASS Concert Subtitle Engine (SKILL.md Rules #5–#12).

Provides:
  - TimedCue / AssEvent models, exact centisecond time & ASS text escaping helpers
  - Dynamic theme loader (`library/themes/*.json` alias discovery) + word-boundary member resolution
  - Static-only FontRegistry (TTCollection unpack, strict `ttcf`/`fvar` rejection, multi-face cmap
    + hmtx metrics, auto `\fn` cmap fallback wrapping)
  - Rule #10 vector zero-origin normalizer & block-tokenized auditor (`normalize_p_zero`, `audit_vector_zero_origin`)
  - OpenCC t2s + JP-kana Simplified Chinese text gate (`check_zh_simplified_text`)
  - Pixel-locked `\an2/\an8\pos` multi-layer glow + foreground emitter (`emit_layered_text`)
  - Strict ASS 6-bit `+33` UUencode / UUdecode + atomic UTF-8 BOM & 100% pure CRLF serializer
  - Fail-fast all-in-one pre-flight gate audit matching `verify_ass_gates.py`
"""

from __future__ import annotations

import functools
import os
import re
import shutil
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fontTools.ttLib import TTCollection, TTFont

from lcs_common import LIB_ROOT, TOOL_ROOT, normalize_chapter_id, read_json

THEMES_DIR: Path = LIB_ROOT / "themes"
WIN_FONTS_DIR: Path = Path(r"C:\Windows\Fonts")

MIN_DURATION_CS: int = 45
HARD_MIN_DURATION_CS: int = 45
MAX_ASS_TIME_CS: int = 3599999  # 9:59:59.99 (strict 1-digit ASS hour field)
SFX_MIN_CS: int = 80
SFX_IDEAL_CS: int = 100
SFX_MAX_CS: int = 120
SFX_GAP_PAD_CS: int = 8

FURIGANA_GATE_RE = re.compile(r"[\u4e00-\u9fff々][（(][ぁ-んァ-ヶー]{1,}[）)]")
NON_FURIGANA_CHORUS_ECHOES: frozenset[str] = frozenset({
    "それでも", "いつまでも", "もういちど", "ありがとう", "ごめんね",
    "ただいま", "おかえり", "ずっと", "もっと", "きっと",
})
ZH_STYLE_GATE_RE = re.compile(
    r"(?:(?:^|_)ZH(?:$|_)|^Title_Sub$|^Title_Sub_ZH$|^Title_Credits$|^MC_ZH$|^Speaker_Tag$)",
    re.IGNORECASE,
)
PROPER_NOUN_ZH_EXEMPT: frozenset[str] = frozenset("燐")
JP_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u30fc]")
ZERO_WIDTH_CODEPOINTS: frozenset[int] = frozenset({0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060, 0xFEFF})

# Legacy fallback alias map (dynamically merged with `"aliases"` from `library/themes/*.json`)
BAND_ALIASES: dict[str, str] = {
    "ave": "ave_mujica", "ave_a": "ave_mujica", "avemujica": "ave_mujica", "ave-mujica": "ave_mujica", "ave_mujica": "ave_mujica",
    "ras": "raise_a_suilen", "ras_a": "raise_a_suilen", "raise-a-suilen": "raise_a_suilen", "raise_a_suilen": "raise_a_suilen",
    "mygo": "mygo", "mygo_a": "mygo", "mygo!!!!!": "mygo",
    "roselia": "roselia", "roselia_a": "roselia", "ros": "roselia",
    "togenashi_togeari": "togenashi_togeari", "togetoge": "togenashi_togeari", "togetoge_a": "togenashi_togeari",
    "togenashi-togeari": "togenashi_togeari", "tgtg": "togenashi_togeari", "gbc": "togenashi_togeari",
}

_ASS_TIME_RE = re.compile(r"^(\d+):(\d{2}):(\d{2})\.(\d{2})$")
_SECTION_HEADER_RE = re.compile(
    r"^\[(Script Info|V4\+? Styles|Events|Fonts|Graphics|Aegisub [^\]]+)\]$",
    re.IGNORECASE,
)
OVERRIDE_TAG_RE = re.compile(
    r"\\(?:(r)([^\\})]*)|(fn)([^\\})]*)|(p)(\d+)(?![a-zA-Z])|(an)(\d)(?![a-zA-Z])|(b)(\d*)(?![a-zA-Z])|(i)([01]?)(?![a-zA-Z]))"
)
_SPEAKER_SPLIT_RE = re.compile(r"[+&＆＋/／・、,]+")
_DRAW_NUM_RE = re.compile(r"-?\d+")

_OPENCC_LOCK = threading.Lock()
_OPENCC_T2S: Any = None


@dataclass
class TimedCue:
    chapter_id: str
    idx: int
    kind: str  # lyric | chorus | climax | rap | shout | whisper | spoken | chorus_bg | vocable | sfx | narration | relay | mc
    start_cs: int
    end_cs: int
    ja: str
    zh: str
    speaker: str = ""
    track_slot: str = "bottom"  # bottom | top_bg | top_narr | sfx_upper
    source_method: str = ""
    confidence: float | None = None
    is_climax_p2: bool = False


@dataclass
class AssEvent:
    layer: int
    start_cs: int
    end_cs: int
    style: str
    name: str
    text: str
    sort_order: int = 0
    margin_l: int = 0
    margin_r: int = 0
    margin_v: int = 0
    effect: str = ""


# ---------------------------------------------------------------------------
# Time, Escaping, Text Gates & Width Helpers
# ---------------------------------------------------------------------------
def sec_to_cs(sec: float) -> int:
    return int(round(sec * 100.0))


def cs_to_ass_time(cs: int) -> str:
    if cs < 0:
        cs = 0
    if cs > MAX_ASS_TIME_CS:
        print(
            f"[ass_core] WARNING: timestamp {cs}cs exceeds 9:59:59.99; clamping to {MAX_ASS_TIME_CS}cs.",
            file=sys.stderr,
        )
        cs = MAX_ASS_TIME_CS
    total_sec, centis = divmod(cs, 100)
    hours, rem = divmod(total_sec, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{centis:02d}"


def ass_time_to_cs(s: str) -> int:
    st = s.strip()
    m = _ASS_TIME_RE.match(st)
    if m:
        h, mi, sec, cs = (int(g) for g in m.groups())
        return ((h * 3600 + mi * 60 + sec) * 100) + cs
    h_s, m_s, rest = st.split(":")
    return int(round((int(h_s) * 3600.0 + int(m_s) * 60.0 + float(rest)) * 100.0))


def escape_ass_text(text: str) -> str:
    """Escape raw subtitle text for ASS Dialogue payload (zero U+200B injection)."""
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("{", "\uff5b").replace("}", "\uff5d")
    # Break literal \N, \n, \h with ASS-native empty override block `{}` (never U+200B).
    s = re.sub(r"\\([Nnh])", r"\\{}\1", s)
    return s.replace("\n", r"\N")


def sanitize_ass_field(text: str) -> str:
    return str(text or "").replace(",", " ").replace("\r", "").replace("\n", "").strip()


def has_cjk(text: str) -> bool:
    return any("\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff" for ch in text)


def _get_opencc_t2s() -> Any:
    global _OPENCC_T2S
    if _OPENCC_T2S is None:
        with _OPENCC_LOCK:
            if _OPENCC_T2S is None:
                import opencc

                _OPENCC_T2S = opencc.OpenCC("t2s")
    return _OPENCC_T2S


@functools.lru_cache(maxsize=8192)
def _is_traditional_zh_char(ch: str) -> bool:
    if ord(ch) < 0x80 or ch in PROPER_NOUN_ZH_EXEMPT:
        return False
    return _get_opencc_t2s().convert(ch) != ch


def check_zh_simplified_text(text: str) -> list[str]:
    """Return Traditional Chinese (via OpenCC t2s) or Japanese kana characters found in a ZH string.

    Exempts verified proper-noun characters in ``PROPER_NOUN_ZH_EXEMPT`` (e.g. ``燐``).
    Characters like ``祐``/``凪``/``鳰`` remain unchanged under OpenCC ``t2s`` and pass cleanly,
    while Traditional forms (``東京``/``樂``/``愛``/``裏``/``無``) and Japanese kana are flagged.
    """
    bad: list[str] = []
    for ch in text:
        if ord(ch) < 0x80:
            continue
        if JP_KANA_RE.match(ch):
            bad.append(ch)
            continue
        if _is_traditional_zh_char(ch):
            bad.append(ch)
    return bad


# Backward-compatible alias for callers still importing `check_non_gb2312`
check_non_gb2312 = check_zh_simplified_text


def find_furigana_violations(visible_text: str) -> list[str]:
    """Return all furigana-pattern matches excluding allowed chorus echoes."""
    hits: list[str] = []
    for m in FURIGANA_GATE_RE.finditer(visible_text):
        inner = m.group(0)[2:-1]
        if inner not in NON_FURIGANA_CHORUS_ECHOES:
            hits.append(m.group(0))
    return hits


def est_text_px(text: str, fs: int, fsp: float = 0.0, latin_scale: float = 0.56) -> float:
    """Fast heuristic pixel width at 1920x1080 (exact match for Ave Mujica / RAS dividers)."""
    max_w = 0.0
    for seg in text.split(r"\N"):
        w = 0.0
        for ch in seg:
            if "\u3000" <= ch <= "\u9fff" or "\uff00" <= ch <= "\uffef":
                w += fs * 0.98 + fsp
            elif ch == " ":
                w += fs * 0.30 + fsp
            else:
                w += fs * latin_scale + fsp
        if w > max_w:
            max_w = w
    return max_w


# ---------------------------------------------------------------------------
# ASS Parsing Helpers (Script Info, Styles, Override Blocks, Rule #10 Vectors)
# ---------------------------------------------------------------------------
def parse_script_info(ass_text: str) -> dict[str, str]:
    """Parse active (uncommented) key/value fields inside ``[Script Info]``."""
    info: dict[str, str] = {}
    in_info = False
    for raw in ass_text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if _SECTION_HEADER_RE.match(ln):
            in_info = ln.lower() == "[script info]"
            continue
        if not in_info or ln.startswith(";") or ln.startswith("!:"):
            continue
        if ":" in ln:
            k, v = ln.split(":", 1)
            info[k.strip().lower()] = v.strip()
    return info


def _parse_bold_flag(raw: str, default: bool = False) -> bool:
    s = raw.strip()
    if not s:
        return default
    try:
        v = int(s)
    except ValueError:
        return default
    if v == 0:
        return False
    if v < 0 or v == 1:
        return True
    return v >= 600


def parse_ass_styles(ass_text: str) -> dict[str, dict[str, Any]]:
    """Parse ``[V4+ Styles]`` into ``style_name -> {font, bold, italic, alignment}``."""
    styles: dict[str, dict[str, Any]] = {}
    in_styles = False
    col_idx = {"name": 0, "fontname": 1, "bold": 7, "italic": 8, "alignment": 18}
    for raw in ass_text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if _SECTION_HEADER_RE.match(ln):
            in_styles = ln.lower() in ("[v4+ styles]", "[v4 styles]")
            continue
        if not in_styles:
            continue
        if ln.lower().startswith("format:"):
            cols = [c.strip().lower() for c in ln.split(":", 1)[1].split(",")]
            for k in ("name", "fontname", "bold", "italic", "alignment"):
                if k in cols:
                    col_idx[k] = cols.index(k)
            continue
        if ln.startswith("Style:"):
            parts = [p.strip() for p in ln[6:].split(",")]
            if len(parts) <= max(col_idx["name"], col_idx["fontname"]):
                continue
            name = parts[col_idx["name"]]
            font = parts[col_idx["fontname"]]
            bold_s = parts[col_idx["bold"]] if col_idx["bold"] < len(parts) else "0"
            italic_s = parts[col_idx["italic"]] if col_idx["italic"] < len(parts) else "0"
            align_s = parts[col_idx["alignment"]] if col_idx["alignment"] < len(parts) else "?"
            styles[name] = {
                "font": font,
                "bold": _parse_bold_flag(bold_s, False),
                "italic": italic_s not in ("", "0"),
                "alignment": align_s or "?",
            }
    return styles


def apply_override_block(
    block_inner: str,
    base_style: dict[str, Any],
    styles_map: dict[str, dict[str, Any]],
    cur_font: str,
    cur_bold: bool,
    cur_italic: bool,
    cur_an: str,
    p_scale: int,
) -> tuple[str, bool, bool, str, int]:
    """Update active font, bold, italic, alignment, and drawing scale from one ``{...}`` block."""
    for m in OVERRIDE_TAG_RE.finditer(block_inner):
        if m.group(1) == "r":
            target_name = m.group(2).strip()
            st = styles_map.get(target_name) if target_name else base_style
            if st is None:
                st = base_style
            cur_font = st.get("font", cur_font)
            cur_bold = bool(st.get("bold", False))
            cur_italic = bool(st.get("italic", False))
            cur_an = str(st.get("alignment", cur_an))
        elif m.group(3) == "fn":
            fv = m.group(4).strip()
            cur_font = fv if fv else base_style.get("font", cur_font)
        elif m.group(5) == "p":
            p_scale = int(m.group(6))
        elif m.group(7) == "an":
            cur_an = m.group(8)
        elif m.group(9) == "b":
            bv = m.group(10).strip()
            cur_bold = _parse_bold_flag(bv, bool(base_style.get("bold", False))) if bv else bool(base_style.get("bold", False))
        elif m.group(11) == "i":
            iv = m.group(12).strip()
            cur_italic = (iv == "1") if iv else bool(base_style.get("italic", False))
    return cur_font, cur_bold, cur_italic, cur_an, p_scale


def normalize_p_zero(path_str: str) -> str:
    """Shift an ASS vector path so min_x == 0 and min_y == 0 (strict SKILL Rule #10)."""
    tokens = path_str.strip().split()
    coords: list[tuple[int, int]] = []
    draw_cmds = {"m", "l", "b", "n", "s", "p", "c"}
    i = 0
    while i < len(tokens):
        if tokens[i] in draw_cmds:
            i += 1
            continue
        if i + 1 >= len(tokens):
            break
        coords.append((int(round(float(tokens[i]))), int(round(float(tokens[i + 1])))))
        i += 2
    if not coords:
        return path_str.strip()
    min_x = min(c[0] for c in coords)
    min_y = min(c[1] for c in coords)
    out: list[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i] in draw_cmds:
            out.append(tokens[i])
            i += 1
        elif i + 1 < len(tokens):
            out.append(str(int(round(float(tokens[i]))) - min_x))
            out.append(str(int(round(float(tokens[i + 1]))) - min_y))
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out)


def audit_vector_zero_origin(ass_text: str) -> tuple[int, int, list[dict[str, Any]]]:
    """Return ``(total_vectors, non_an7_vectors, violations)`` across all Dialogue lines.

    Properly tokenizes ``{...}`` override blocks (handling ``\\pN`` anywhere inside a block,
    tracking final ``\\an`` with Style ``Alignment`` column fallback, parsing drawing coordinates
    ONLY from text runs while ``p_scale > 0``, and guarding 1-number paths safely).
    """
    styles_map = parse_ass_styles(ass_text)
    vec_total = 0
    vec_non_an7 = 0
    bad: list[dict[str, Any]] = []

    for ln_no, ln in enumerate(ass_text.splitlines(), 1):
        if not ln.startswith("Dialogue:") or "\\p" not in ln:
            continue
        parts = ln[9:].strip().split(",", 9)
        if len(parts) < 10:
            continue
        style_name = parts[3].strip()
        base_style = styles_map.get(style_name, {"font": "", "bold": False, "italic": False, "alignment": "?"})
        txt = parts[9]

        cur_font = base_style["font"]
        cur_bold = bool(base_style["bold"])
        cur_italic = bool(base_style["italic"])
        cur_an = str(base_style.get("alignment", "?"))
        p_scale = 0
        draw_runs: list[str] = []
        saw_vector = False

        for tok in re.split(r"(\{[^}]*\})", txt):
            if not tok:
                continue
            if tok.startswith("{") and tok.endswith("}"):
                cur_font, cur_bold, cur_italic, cur_an, p_scale = apply_override_block(
                    tok[1:-1], base_style, styles_map, cur_font, cur_bold, cur_italic, cur_an, p_scale,
                )
                if p_scale > 0:
                    saw_vector = True
                continue
            if p_scale > 0 and tok.strip():
                draw_runs.append(tok)

        if not saw_vector:
            continue
        vec_total += 1
        if cur_an != "7":
            vec_non_an7 += 1
            nums = [int(x) for x in _DRAW_NUM_RE.findall(" ".join(draw_runs))]
            pair_n = len(nums) - (len(nums) % 2)
            xs, ys = nums[0:pair_n:2], nums[1:pair_n:2]
            if xs and ys and (min(xs) != 0 or min(ys) != 0):
                bad.append({"line": ln_no, "an": cur_an, "min_x": min(xs), "min_y": min(ys)})

    return vec_total, vec_non_an7, bad


# Backward-compatible alias
audit_rule10_text = audit_vector_zero_origin


# ---------------------------------------------------------------------------
# Dynamic Theme Alias Discovery & Member Identity / Color Resolution
# ---------------------------------------------------------------------------
def discover_theme_aliases(themes_dir: Path = THEMES_DIR) -> dict[str, Path]:
    """Scan ``themes_dir/*.json`` for stem, ``band``, and ``aliases`` to map keys -> theme paths."""
    mapping: dict[str, Path] = {}
    if not themes_dir.exists():
        return mapping
    for jp in sorted(themes_dir.glob("*.json")):
        mapping[jp.stem.lower()] = jp
        try:
            data = read_json(jp)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        band_id = str(data.get("band") or "").strip().lower()
        if band_id:
            mapping[band_id] = jp
        for al in data.get("aliases") or []:
            k = str(al or "").strip().lower()
            if k:
                mapping[k] = jp
    return mapping


def resolve_theme_path(band_or_path: str | Path, themes_dir: Path = THEMES_DIR) -> Path:
    p = Path(band_or_path)
    if p.exists() and p.is_file():
        return p
    raw_key = str(band_or_path).strip().lower()
    if not raw_key:
        raise FileNotFoundError(f"Empty band/theme selector (themes_dir={themes_dir})")

    dynamic = discover_theme_aliases(themes_dir)
    if raw_key in dynamic:
        return dynamic[raw_key]

    legacy = BAND_ALIASES.get(raw_key, raw_key)
    if legacy in dynamic:
        return dynamic[legacy]

    cand = themes_dir / f"{legacy}.json"
    if cand.exists():
        return cand
    raise FileNotFoundError(f"Unknown band/theme {band_or_path!r} (looked in {themes_dir})")


def load_theme(band_or_path: str | Path, themes_dir: Path = THEMES_DIR) -> dict[str, Any]:
    path = resolve_theme_path(band_or_path, themes_dir)
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"Theme file {path} must contain a JSON object")
    data["_theme_path"] = str(path)
    return data


def _is_latin_alias(al: str) -> bool:
    return all(ord(c) < 128 or c in "²³āīūēōäöüéèê" for c in al)


def _match_alias_in_text(al: str, tl: str) -> bool:
    if len(al) < 2:
        return False
    if _is_latin_alias(al):
        return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(al)}(?![A-Za-z0-9_])", tl))
    return al in tl


def resolve_member(speaker_raw: str, theme: dict[str, Any]) -> tuple[str, str, str, str, str]:
    """Resolve speaker -> ``(canonical_id, display_zh, display_en, text_bgr, bar_bgr)``."""
    s = speaker_raw.strip()
    mc_cfg = theme.get("members_config", {})
    default_text = mc_cfg.get("default_text_bgr", "&HFFFFFF&")
    default_bar = mc_cfg.get("default_bar_bgr", default_text)
    if not s:
        return ("", "", "", default_text, default_bar)

    members: dict[str, dict[str, Any]] = theme.get("members", {})
    alias_pairs: list[tuple[str, str]] = []
    for cid, info in members.items():
        alias_pairs.append((cid.lower(), cid))
        for al in info.get("aliases", []):
            al_l = str(al).strip().lower()
            if al_l:
                alias_pairs.append((al_l, cid))
    # Sort longer aliases first to avoid partial collisions
    alias_pairs.sort(key=lambda x: len(x[0]), reverse=True)

    def match_one(tok: str) -> str | None:
        tl = tok.strip().lower()
        if not tl:
            return None
        for al, cid in alias_pairs:
            if tl == al:
                return cid
        for al, cid in alias_pairs:
            if _match_alias_in_text(al, tl):
                return cid
        return None

    parts = [p.strip() for p in _SPEAKER_SPLIT_RE.split(s) if p.strip()]
    if len(parts) > 1:
        ids: list[str] = []
        for p in parts:
            cid = match_one(p)
            if cid and cid not in ids:
                ids.append(cid)
        if len(ids) >= 2:
            if len(ids) >= 4 and "all" in members:
                m = members["all"]
                return ("all", m["display_zh"], m.get("display_en", ""), m["text_bgr"], m.get("bar_bgr", m["text_bgr"]))
            zh = " · ".join(members[c]["display_zh"] for c in ids)
            en = " & ".join(members[c].get("display_en", "") for c in ids if members[c].get("display_en"))
            m0 = members[ids[0]]
            return (ids[0], zh, en, m0["text_bgr"], m0.get("bar_bgr", m0["text_bgr"]))

    cid = match_one(s)
    if cid:
        m = members[cid]
        return (cid, m["display_zh"], m.get("display_en", ""), m["text_bgr"], m.get("bar_bgr", m["text_bgr"]))
    return ("other", s, "", default_text, default_bar)


# ---------------------------------------------------------------------------
# Static-Only FontRegistry (Rules #5 & #11: Zero TTC, Zero VF fvar)
# ---------------------------------------------------------------------------
class FontRegistry:
    """Extracts/validates static TTFs from theme JSON, provides multi-face cmap, hmtx metrics & auto-\\fn wrapping."""

    def __init__(self, theme: dict[str, Any], cache_dir: Path, win_fonts_dir: Path = WIN_FONTS_DIR):
        self.theme = theme
        self.cache_dir = cache_dir
        self.win_fonts_dir = win_fonts_dir
        self.faces: list[dict[str, Any]] = theme["fonts"]["faces"]
        self.roles: dict[str, dict[str, Any]] = theme["fonts"]["roles"]
        self.ttf_paths: dict[str, Path] = {}
        self.cmaps: dict[str, set[int]] = {}
        self.metrics: dict[str, tuple[int, dict[int, str], dict[str, tuple[int, int]]]] = {}
        self.family_to_ttf: dict[str, str] = {}
        self.family_bold_tag: dict[str, str] = {}
        self.face_to_ttf: dict[tuple[str, bool, bool], str] = {}
        self.fallback_chains: dict[str, list[tuple[str, str]]] = {}
        self._load_all()

    def _load_all(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        for face in self.faces:
            ttf_name = face["ttf_name"]
            dst = self.cache_dir / ttf_name
            if not dst.exists():
                src = self.win_fonts_dir / face["win_src"]
                if not src.exists():
                    raise FileNotFoundError(f"Missing Windows static font: {src}")
                ttc_idx = face.get("ttc_idx")
                if ttc_idx is not None:
                    ttc = TTCollection(str(src))
                    ttc.fonts[int(ttc_idx)].save(str(dst))
                    ttc.close()
                else:
                    shutil.copy2(src, dst)
            if dst.read_bytes()[:4] == b"ttcf":
                raise RuntimeError(f"RULE #11 VIOLATION: TTC collection prohibited: {dst}")
            tf = TTFont(str(dst))
            if "fvar" in tf:
                tf.close()
                raise RuntimeError(f"RULE #5 VIOLATION: Variable Font prohibited: {dst}")
            cmap_d = tf.getBestCmap() or {}
            self.ttf_paths[ttf_name] = dst
            self.cmaps[ttf_name] = set(cmap_d.keys())
            self.metrics[ttf_name] = (int(tf["head"].unitsPerEm), dict(cmap_d), dict(tf["hmtx"].metrics))
            tf.close()

            fam = face["orig_family"]
            sub = str(face.get("subfamily", "Regular")).lower()
            btag = str(face.get("bold_tag", "\\b0"))
            is_bold = ("bold" in sub) or ("\\b1" in btag)
            is_italic = ("italic" in sub) or ("oblique" in sub) or ("\\i1" in btag)
            self.face_to_ttf[(fam, is_bold, is_italic)] = ttf_name
            if fam not in self.family_to_ttf or face.get("primary_for_family"):
                self.family_to_ttf[fam] = ttf_name
                self.family_bold_tag[fam] = btag

        # Build fallback chains per TTF (honoring theme order if provided, else role order)
        role_order = [self.roles[r] for r in ("jp", "zh", "en", "mono") if r in self.roles]
        custom_fb = self.theme["fonts"].get("fallback_order", {})
        for face in self.faces:
            ttf = face["ttf_name"]
            if ttf in custom_fb:
                chain = [(entry[0], entry[1]) for entry in custom_fb[ttf]]
            else:
                chain = []
                for rinfo in role_order:
                    rt = rinfo["ttf_name"]
                    if rt != ttf and not any(x[0] == rt for x in chain):
                        chain.append((rt, f"\\fn{rinfo['family']}{rinfo['bold_tag']}"))
            self.fallback_chains[ttf] = chain

    def resolve_face_ttf(self, family: str, bold: bool = False, italic: bool = False) -> str | None:
        """Resolve exact bundled TTF for ``(family, bold, italic)`` with clean style fallback."""
        for key in (
            (family, bold, italic),
            (family, bold, False),
            (family, False, italic),
            (family, False, False),
        ):
            if key in self.face_to_ttf:
                return self.face_to_ttf[key]
        return self.family_to_ttf.get(family)

    def role_font(self, role: str) -> tuple[str, str, str]:
        """Return ``(family_name, ttf_name, bold_tag)`` for role (``'jp'|'zh'|'en'|'mono'``)."""
        r = self.roles.get(role) or self.roles["en"]
        return r["family"], r["ttf_name"], r["bold_tag"]

    def measure_ttf_px(self, text: str, ttf_name: str, fs: int, fsp: float = 0.0) -> float:
        if not text:
            return 0.0
        narrow_ttfs = set(self.theme["fonts"].get("narrow_em_ttfs", []))
        order = [ttf_name] + [fn for fn, _ in self.fallback_chains.get(ttf_name, [])]
        max_w = 0.0
        for seg in text.split(r"\N"):
            w = 0.0
            for ch in seg:
                cp = ord(ch)
                adv = None
                for fn in order:
                    met = self.metrics.get(fn)
                    if not met:
                        continue
                    upem, cmap_d, hmtx = met
                    gname = cmap_d.get(cp)
                    if gname and gname in hmtx:
                        em_scale = 0.90 if fn in narrow_ttfs else 0.94
                        adv = (hmtx[gname][0] / upem) * fs * em_scale
                        break
                if adv is None:
                    adv = fs * (0.98 if ("\u3000" <= ch <= "\u9fff") else 0.60)
                w += adv + fsp
            if seg:
                w = max(0.0, w - fsp)
            max_w = max(max_w, w)
        return max_w

    def measure_text(self, text: str, ttf_name: str, fs: int, fsp: float = 0.0, mode: str | None = None) -> float:
        m = mode or self.theme.get("width_mode", "ttf")
        if m == "heuristic":
            return est_text_px(text, fs, fsp)
        return self.measure_ttf_px(text, ttf_name, fs, fsp)

    def cmap_safe_span(
        self,
        text: str,
        primary_ttf: str,
        primary_restore_tags: str,
        fallback_override: list[tuple[str, str]] | None = None,
    ) -> str:
        """Guarantee 100% TrueType cmap coverage by wrapping missing glyphs into fallback static TTFs.

        Preserves ASS-native empty override breaks (``{}``) from ``escape_ass_text`` and skips
        control/zero-width format characters safely.
        """
        if not text:
            return ""
        p_cmap = self.cmaps[primary_ttf]
        if fallback_override is not None:
            # Always append remaining default fallback chain entries so a partial override never truncates coverage
            seen_fb = {primary_ttf} | {fb_ttf for fb_ttf, _ in fallback_override}
            fb_chain = list(fallback_override) + [
                entry for entry in self.fallback_chains.get(primary_ttf, []) if entry[0] not in seen_fb
            ]
        else:
            fb_chain = self.fallback_chains[primary_ttf]

        out: list[str] = []
        active = primary_ttf
        i, n = 0, len(text)
        while i < n:
            if text[i : i + 2] == "{}":
                out.append("{}")
                i += 2
                continue
            if text[i] == "\\" and i + 1 < n and text[i + 1] in ("N", "n", "h"):
                out.append(text[i : i + 2])
                i += 2
                continue
            ch = text[i]
            cp = ord(ch)
            if cp <= 0x20 or cp in ZERO_WIDTH_CODEPOINTS:
                out.append(ch)
                i += 1
                continue
            if cp in p_cmap:
                if active != primary_ttf:
                    out.append(f"{{{primary_restore_tags}}}")
                    active = primary_ttf
                out.append(ch)
            else:
                found = False
                for fb_ttf, fb_tags in fb_chain:
                    if fb_ttf in self.cmaps and cp in self.cmaps[fb_ttf]:
                        if active != fb_ttf:
                            out.append(f"{{{fb_tags}}}")
                            active = fb_ttf
                        out.append(ch)
                        found = True
                        break
                if not found:
                    raise ValueError(
                        f"Glyph {ch!r} (U+{cp:04X}) missing from ALL bundled fonts in theme {self.theme['band']}!"
                    )
            i += 1
        if active != primary_ttf:
            out.append(f"{{{primary_restore_tags}}}")
        return "".join(out)


# ---------------------------------------------------------------------------
# Pixel-Locked Multi-Layer Text Emitter (\an2/\an8\pos)
# ---------------------------------------------------------------------------
def emit_layered_text(
    out: list[AssEvent],
    s_cs: int,
    e_cs: int,
    style: str,
    actor: str,
    x: int,
    y: int,
    an: int,
    text: str,
    layers: list[dict[str, Any]],
    shared_tags: str = "",
    base_order: int = 20,
) -> None:
    """Emit pixel-locked glow/foreground layers at exact (x, y) with 0px offset."""
    if not text:
        return
    for idx, lspec in enumerate(layers):
        lnum = int(lspec["layer"])
        ltags = str(lspec.get("tags", ""))
        order = int(lspec.get("sort_order", base_order + idx))
        out.append(AssEvent(
            lnum, s_cs, e_cs, style, actor,
            f"{{\\an{an}\\pos({x},{y}){shared_tags}{ltags}}}{text}",
            order,
        ))


# ---------------------------------------------------------------------------
# Strict ASS UUencode / UUdecode & Atomic BOM+CRLF Serialization
# ---------------------------------------------------------------------------
def ass_uu_encode(data: bytes) -> list[str]:
    out: list[str] = []
    n = len(data)
    i = 0
    while i + 3 <= n:
        v = (data[i] << 16) | (data[i + 1] << 8) | data[i + 2]
        out.extend(chr(((v >> s) & 0x3F) + 33) for s in (18, 12, 6, 0))
        i += 3
    rem = n - i
    if rem == 1:
        b0 = data[i]
        out.extend([chr(((b0 >> 2) & 0x3F) + 33), chr(((b0 & 0x03) << 4) + 33)])
    elif rem == 2:
        b0, b1 = data[i], data[i + 1]
        out.extend([
            chr(((b0 >> 2) & 0x3F) + 33),
            chr((((b0 & 0x03) << 4) | ((b1 >> 4) & 0x0F)) + 33),
            chr(((b1 & 0x0F) << 2) + 33),
        ])
    s = "".join(out)
    return [s[j : j + 80] for j in range(0, len(s), 80)]


def ass_uu_decode(lines: list[str]) -> bytes:
    s = "".join(ln.strip() for ln in lines)
    vals: list[int] = []
    for pos, ch in enumerate(s):
        code = ord(ch)
        if code < 33 or code > 96:
            raise ValueError(f"Invalid ASS UUencode character {ch!r} (ord={code}) at offset {pos}")
        vals.append(code - 33)
    n = len(vals)
    rem = n % 4
    if rem == 1:
        raise ValueError(f"Invalid ASS UUencode payload length {n} (mod 4 == 1)")
    out = bytearray()
    i = 0
    while i + 4 <= n:
        v = (vals[i] << 18) | (vals[i + 1] << 12) | (vals[i + 2] << 6) | vals[i + 3]
        out.extend([(v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF])
        i += 4
    if rem == 2:
        out.append(((vals[i] << 2) | (vals[i + 1] >> 4)) & 0xFF)
    elif rem == 3:
        out.append(((vals[i] << 2) | (vals[i + 1] >> 4)) & 0xFF)
        out.append((((vals[i + 1] & 0x0F) << 4) | (vals[i + 2] >> 2)) & 0xFF)
    return bytes(out)


def write_ass_bom_crlf(
    path: Path,
    script_info_lines: list[str],
    style_lines: list[str],
    events: list[AssEvent],
) -> bytes:
    evs_sorted = sorted(events, key=lambda e: (e.start_cs, e.end_cs, e.layer, e.sort_order, e.style))
    clean_info = [str(ln).replace("\r", "").replace("\n", " ") for ln in script_info_lines]
    clean_styles = [str(ln).replace("\r", "").replace("\n", " ") for ln in style_lines]
    lines = [
        *clean_info,
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        *clean_styles,
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for ev in evs_sorted:
        st_clean = sanitize_ass_field(ev.style)
        nm_clean = sanitize_ass_field(ev.name)
        ef_clean = sanitize_ass_field(ev.effect)
        tx_clean = str(ev.text).replace("\r\n", r"\N").replace("\r", r"\N").replace("\n", r"\N")
        lines.append(
            f"Dialogue: {int(ev.layer)},{cs_to_ass_time(ev.start_cs)},{cs_to_ass_time(ev.end_cs)},"
            f"{st_clean},{nm_clean},{int(ev.margin_l)},{int(ev.margin_r)},{int(ev.margin_v)},{ef_clean},{tx_clean}"
        )
    content = ("\n".join(lines) + "\n").replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")
    raw = b"\xef\xbb\xbf" + content.encode("utf-8")
    if not raw.startswith(b"\xef\xbb\xbf"):
        raise RuntimeError("UTF-8 BOM verification failed during ASS serialization")
    stripped = raw.replace(b"\r\n", b"")
    if b"\n" in stripped or b"\r" in stripped:
        raise RuntimeError("Pure CRLF verification failed during ASS serialization")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        tmp.write_bytes(raw)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return raw


# ---------------------------------------------------------------------------
# Fail-Fast Pre-Flight Hard Gate Auditor (100% Aligned with verify_ass_gates.py)
# ---------------------------------------------------------------------------
def audit_ass_hard_gates(
    ass_path: Path,
    cues: list[TimedCue],
    events: list[AssEvent],
    font_reg: FontRegistry,
    max_dur_cs: int,
) -> dict[str, Any]:
    raw = ass_path.read_bytes()
    has_bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    lf_only = len(re.findall(r"(?<!\r)\n", text))
    cr_only = len(re.findall(r"\r(?!\n)", text))

    sinfo = parse_script_info(text)
    has_res = sinfo.get("playresx") == "1920" and sinfo.get("playresy") == "1080"
    has_709 = sinfo.get("ycbcr matrix", "").lower() == "tv.709"
    has_scaled = sinfo.get("scaledborderandshadow", "").lower() == "yes"

    oob = sum(1 for e in events if e.start_cs < 0 or e.end_cs > max_dur_cs)
    bad_ord = sum(1 for e in events if e.end_cs <= e.start_cs)
    short_non_draw = [
        {"style": e.style, "name": e.name, "dur_cs": e.end_cs - e.start_cs}
        for e in events if e.style != "FX_Draw" and (e.end_cs - e.start_cs) < MIN_DURATION_CS
    ]

    overlaps = []
    by_slot: dict[str, list[TimedCue]] = {}
    for c in cues:
        by_slot.setdefault(c.track_slot, []).append(c)
    for slot, grp in by_slot.items():
        grp_s = sorted(grp, key=lambda x: (x.start_cs, x.end_cs))
        for i in range(len(grp_s) - 1):
            if grp_s[i].end_cs > grp_s[i + 1].start_cs:
                overlaps.append({"slot": slot, "a": grp_s[i].chapter_id, "b": grp_s[i + 1].chapter_id})

    vec_total, vec_non_an7, rule10_bad = audit_vector_zero_origin(text)
    styles_map = parse_ass_styles(text)

    malformed: list[int] = []
    bad_braces: list[dict[str, Any]] = []
    furigana_hits: list[dict[str, Any]] = []
    trad_hits: list[dict[str, Any]] = []
    missing_glyphs: list[dict[str, Any]] = []
    unknown_fonts: set[str] = set()
    total_chars = 0

    for ln_no, ln in enumerate(text.splitlines(), 1):
        if not ln.startswith("Dialogue:"):
            continue
        parts = ln[9:].strip().split(",", 9)
        if len(parts) < 10:
            malformed.append(ln_no)
            continue
        style_name = parts[3].strip()
        txt = parts[9]
        if txt.count("{") != txt.count("}"):
            bad_braces.append({"line": ln_no, "text": txt[:80]})

        base_style = styles_map.get(style_name, {"font": "", "bold": False, "italic": False, "alignment": "?"})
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
            ttf = font_reg.resolve_face_ttf(cur_font, cur_bold, cur_italic)
            if not ttf:
                unknown_fonts.add(cur_font)
                continue
            cmap = font_reg.cmaps[ttf]
            clean = tok.replace(r"\N", "").replace(r"\n", "").replace(r"\h", "\u00a0")
            for ch in clean:
                cp = ord(ch)
                if cp <= 0x20 or cp in ZERO_WIDTH_CODEPOINTS:
                    continue
                total_chars += 1
                if cp not in cmap:
                    missing_glyphs.append({
                        "line": ln_no, "font": cur_font, "ttf": ttf,
                        "bold": cur_bold, "italic": cur_italic,
                        "char": ch, "cp": f"U+{cp:04X}",
                    })

        if not visible_parts:
            continue
        vis = "".join(visible_parts).replace(r"\N", " ").replace(r"\n", " ").replace(r"\h", " ").strip()
        furi_matches = find_furigana_violations(vis)
        if furi_matches:
            furigana_hits.append({"line": ln_no, "style": style_name, "matches": furi_matches, "text": vis[:80]})
        if ZH_STYLE_GATE_RE.search(style_name):
            tr = check_zh_simplified_text(vis)
            if tr:
                trad_hits.append({"line": ln_no, "style": style_name, "chars": sorted(set(tr)), "text": vis[:80]})

    passed = (
        has_bom and lf_only == 0 and cr_only == 0 and has_res and has_709 and has_scaled
        and len(malformed) == 0 and oob == 0 and bad_ord == 0
        and len(overlaps) == 0 and len(short_non_draw) == 0
        and len(bad_braces) == 0 and len(furigana_hits) == 0 and len(trad_hits) == 0
        and len(rule10_bad) == 0 and len(unknown_fonts) == 0 and len(missing_glyphs) == 0
    )
    return {
        "passed": passed,
        "has_utf8_bom": has_bom,
        "pure_crlf": (lf_only == 0 and cr_only == 0),
        "playres_1080p": has_res,
        "ycbcr_tv709": has_709,
        "scaled_border_and_shadow": has_scaled,
        "malformed_dialogues": len(malformed),
        "oob": oob,
        "bad_order": bad_ord,
        "same_track_overlaps": len(overlaps),
        "short_under_0_45s": len(short_non_draw),
        "bad_braces": len(bad_braces),
        "furigana_hits": len(furigana_hits),
        "zh_simplified_hits": len(trad_hits),
        "non_gb2312_zh_hits": len(trad_hits),
        "total_vectors": vec_total,
        "non_an7_vectors": vec_non_an7,
        "NON_ZERO_ORIGIN_NON_AN7_COUNT": len(rule10_bad),
        "total_chars_checked": total_chars,
        "unknown_fonts": sorted(unknown_fonts),
        "missing_glyphs": len(missing_glyphs),
        "samples": {
            "malformed": malformed[:5],
            "overlaps": overlaps[:5],
            "short": short_non_draw[:5],
            "furigana": furigana_hits[:5],
            "zh_simplified": trad_hits[:5],
            "non_gb2312": trad_hits[:5],
            "rule10": rule10_bad[:5],
            "missing": missing_glyphs[:10],
        },
    }
