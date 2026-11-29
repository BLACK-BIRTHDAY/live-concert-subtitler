#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared LRC parser and multi-layout LRC file resolver.

Supports UTF-8-SIG (BOM), ``[offset:±ms]`` header shifts (following the LRC
specification / FFmpeg ``lrcdec.c``: positive offset shifts lyrics earlier),
multiple leading ``[mm:ss]`` / ``[mm:ss.xx]`` / ``[mm:ss.xxx]`` / ``[mm:ss:xx]``
timestamps per line, optional blank phrase-end markers, bilingual duplicate
filtering, and single-day / dual-day / permanent-library path resolution.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from lcs_common import LIB_ROOT, normalize_chapter_id

_OFFSET_RE = re.compile(r"^\[offset:\s*([+-]?\d+)\s*\]$", re.IGNORECASE)
_TS_TAG_RE = re.compile(r"^\[(\d+):(\d{1,2})(?:[.:](\d+))?\]\s*")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_HAN_RE = re.compile(r"[\u3400-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
# High-frequency Simplified Chinese function chars absent from standard Japanese lyrics.
_ZH_ONLY_HINT_RE = re.compile(r"[这们吗呢吧么没让给为与却虽经还只总觉样里个它你的了着]")


def _has_non_cp932_han(text: str) -> bool:
    for ch in text:
        if "\u3400" <= ch <= "\u9fff":
            try:
                ch.encode("cp932")
            except UnicodeEncodeError:
                return True
    return False


def _is_likely_pure_zh(text: str) -> bool:
    """Return True if ``text`` looks like a Chinese translation line rather than JP/EN."""
    if _KANA_RE.search(text):
        return False
    han_cnt = len(_HAN_RE.findall(text))
    if han_cnt == 0:
        return False
    latin_cnt = len(_LATIN_RE.findall(text))
    if latin_cnt >= han_cnt and latin_cnt >= 2:
        return False
    return True


def _original_lyric_rank(text: str, seq_idx: int) -> tuple[int, int, int, int]:
    """Rank candidate lines sharing an identical timestamp (higher = prefer to keep)."""
    has_kana = 1 if _KANA_RE.search(text) else 0
    han_cnt = len(_HAN_RE.findall(text))
    latin_cnt = len(_LATIN_RE.findall(text))
    latin_dom = 1 if (latin_cnt >= 2 and latin_cnt >= han_cnt) else 0
    not_simp_zh = 0 if (not has_kana and (_has_non_cp932_han(text) or bool(_ZH_ONLY_HINT_RE.search(text)))) else 1
    return (has_kana, latin_dom, not_simp_zh, -seq_idx)


def _dedup_same_timestamp_group(
    group: list[tuple[float, str, int]],
) -> list[tuple[float, str]]:
    if len(group) == 1:
        return [(group[0][0], group[0][1])]

    # Collapse exact text duplicates first (preserving earliest seq order).
    unique: list[tuple[float, str, int]] = []
    seen_txt: set[str] = set()
    for item in group:
        if item[1] not in seen_txt:
            seen_txt.add(item[1])
            unique.append(item)
    if len(unique) == 1:
        return [(unique[0][0], unique[0][1])]

    pure_zh_flags = [_is_likely_pure_zh(txt) for _, txt, _ in unique]
    non_zh_items = [item for item, is_zh in zip(unique, pure_zh_flags) if not is_zh]

    if non_zh_items and any(pure_zh_flags):
        # Bilingual pair (JP/EN original + ZH translation): keep non-ZH original(s).
        return [(t, txt) for t, txt, _ in non_zh_items]

    if all(pure_zh_flags):
        # Both lines are pure Han (e.g., Japanese kanji-only line + Simplified ZH translation).
        # Drop Simplified Chinese duplicates only when at least one line looks non-Simplified.
        non_simp = [
            item
            for item in unique
            if not (_has_non_cp932_han(item[1]) or bool(_ZH_ONLY_HINT_RE.search(item[1])))
        ]
        if non_simp and len(non_simp) < len(unique):
            return [(t, txt) for t, txt, _ in non_simp]
        best = max(unique, key=lambda x: _original_lyric_rank(x[1], x[2]))
        return [(best[0], best[1])]

    # Neither line looks like a Chinese translation (e.g., genuine simultaneous JP+EN duet).
    return [(t, txt) for t, txt, _ in unique]


def parse_lrc(
    path: Path | str,
    *,
    keep_blank_markers: bool = False,
    dedup_bilingual: bool = True,
) -> list[tuple[float, str]]:
    """Parse an ``.lrc`` file into chronologically sorted ``(seconds, text)`` pairs.

    Features:
        - Reads with ``utf-8-sig`` (handles UTF-8 BOM cleanly).
        - Honors ``[offset:±ms]`` header tags (positive offset shifts timestamps earlier).
        - Expands all leading ``[mm:ss]``, ``[mm:ss.xx]``, ``[mm:ss.xxx]``, and
          ``[mm:ss:xx]`` multi-timestamp tags per line.
        - Optionally preserves empty phrase-end markers (``keep_blank_markers=True``).
        - Optionally filters bilingual Chinese translation duplicates sharing an
          identical timestamp within ``0.01s`` (``dedup_bilingual=True``).
    """
    p = Path(path)
    raw_lines = p.read_text(encoding="utf-8-sig", errors="replace").splitlines()

    offset_sec = 0.0
    for line in raw_lines:
        m_off = _OFFSET_RE.match(line.strip())
        if m_off:
            offset_sec = int(m_off.group(1)) / 1000.0
            break

    parsed: list[tuple[float, str, int]] = []
    seq = 0
    for raw in raw_lines:
        rest = raw.strip()
        if not rest:
            continue
        ts_list: list[float] = []
        while True:
            m = _TS_TAG_RE.match(rest)
            if not m:
                break
            minutes = int(m.group(1))
            seconds = int(m.group(2))
            frac_s = m.group(3)
            frac = (int(frac_s) / (10 ** len(frac_s))) if frac_s else 0.0
            t = max(0.0, minutes * 60.0 + seconds + frac - offset_sec)
            ts_list.append(t)
            rest = rest[m.end() :]
        if not ts_list:
            continue
        txt = rest.strip()
        if not txt and not keep_blank_markers:
            continue
        for t in ts_list:
            parsed.append((t, txt, seq))
            seq += 1

    # Stable chronological sort (preserves source order on exact ties).
    parsed.sort(key=lambda item: (item[0], item[2]))

    if not dedup_bilingual:
        return [(t, txt) for t, txt, _ in parsed]

    # Group entries within 0.01s to filter bilingual translation duplicates without
    # disturbing distinct lyric lines or blank phrase-end markers.
    out: list[tuple[float, str]] = []
    i = 0
    n = len(parsed)
    while i < n:
        t0 = parsed[i][0]
        j = i + 1
        while j < n and abs(parsed[j][0] - t0) <= 0.01:
            j += 1
        bucket = parsed[i:j]
        non_empty = [x for x in bucket if x[1]]
        blanks = [x for x in bucket if not x[1]]
        if non_empty:
            out.extend(_dedup_same_timestamp_group(non_empty))
        elif blanks and keep_blank_markers:
            out.append((blanks[0][0], ""))
        i = j

    return out


def resolve_lrc_path(
    proj_dir: Path | str,
    ch_id: str,
    ch_meta: dict[str, Any] | None = None,
    slug: str = "",
    *,
    lrc_dir: Path | str | None = None,
) -> Path | None:
    """Resolve an ``.lrc`` file across single-day, dual-day, and permanent library layouts.

    Search precedence:
        1. Explicit ``ch_meta["lrc_file"]`` (absolute, or relative to explicit ``lrc_dir``,
           ``proj_dir/research/lrc``, ``proj_dir.parent/research/lrc``, ``proj_dir``,
           ``proj_dir.parent``, or ``LIB_ROOT``).
        2. ``{slug}.lrc`` and ``{ch_id}.lrc`` (even when ``slug == ""``) under
           explicit ``lrc_dir``, ``proj_dir/research/lrc``, and ``proj_dir.parent/research/lrc``.
        3. Permanent library ``LIB_ROOT / "lrc"`` (direct, band subdir if known,
           or any band subdir).
    """
    proj = Path(proj_dir).resolve()
    parent = proj.parent
    meta = ch_meta if isinstance(ch_meta, dict) else {}

    eff_slug = (slug or str(meta.get("slug") or "")).strip()
    raw_ch = str(ch_id or "").strip()
    norm_ch = normalize_chapter_id(raw_ch)

    base_lrc_dirs: list[Path] = []
    seen_dirs: set[str] = set()

    def _add_dir(d: Path) -> None:
        key = os.path.normcase(str(d))
        if key not in seen_dirs:
            seen_dirs.add(key)
            base_lrc_dirs.append(d)

    if lrc_dir is not None:
        _add_dir(Path(lrc_dir).resolve())
    _add_dir(proj / "research" / "lrc")
    if parent != proj:
        _add_dir(parent / "research" / "lrc")

    candidates: list[Path] = []
    seen_files: set[str] = set()

    def _add_file(p: Path) -> None:
        key = os.path.normcase(str(p))
        if key not in seen_files:
            seen_files.add(key)
            candidates.append(p)

    # 1. Explicit manifest lrc_file
    lrc_file_val = str(meta.get("lrc_file") or "").strip()
    if lrc_file_val:
        lf = Path(lrc_file_val)
        if lf.is_absolute():
            _add_file(lf)
        else:
            for d in base_lrc_dirs:
                _add_file(d / lf)
            _add_file(proj / lf)
            if parent != proj:
                _add_file(parent / lf)
            _add_file(LIB_ROOT / lf)
            _add_file(LIB_ROOT / "lrc" / lf)

    # 2. {slug}.lrc and {ch_id}.lrc across explicit/project/dual-day research/lrc dirs
    stems: list[str] = []
    if eff_slug:
        stems.append(eff_slug)
    if raw_ch and raw_ch not in stems:
        stems.append(raw_ch)
    if norm_ch and norm_ch not in stems:
        stems.append(norm_ch)

    for d in base_lrc_dirs:
        for st in stems:
            _add_file(d / f"{st}.lrc")

    # 3. Permanent library LIB_ROOT / "lrc"
    lib_lrc_root = LIB_ROOT / "lrc"
    if eff_slug and lib_lrc_root.exists():
        _add_file(lib_lrc_root / f"{eff_slug}.lrc")
        band = str(meta.get("band") or "").strip().lower()
        if band:
            _add_file(lib_lrc_root / band / f"{eff_slug}.lrc")
        for sub in sorted(lib_lrc_root.iterdir()):
            if sub.is_dir():
                _add_file(sub / f"{eff_slug}.lrc")

    for cand in candidates:
        try:
            if cand.is_file() and cand.stat().st_size > 0:
                return cand
        except OSError:
            continue
    return None


__all__ = [
    "parse_lrc",
    "resolve_lrc_path",
]
