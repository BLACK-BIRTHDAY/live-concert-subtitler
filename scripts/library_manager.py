#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Permanent Song, LRC & Band Glossary Library Manager + Environment Doctor for live-concert-subtitler.

Library layout (default: <TOOL_ROOT>/library/):
  - songs/<band>/<slug>.json       Studio-clean bilingual lyrics + sung_ja + reading + metadata
  - lrc/<band>/<slug>.lrc          Synced studio LRCLIB timing prior
  - glossaries/<band>.json         Merged band members, nicknames, Rule #11 ASR homophone traps, live terms
  - themes/<band>.json             5-band unified ASS theme definitions
  - voices/bands.json              VA-centric band roster and lineup mapping
  - index.json                     Fast normalized lookup index across songs, glossaries & themes

Usage:
  python library_manager.py archive --proj-dir D:\concert_sub --band raise_a_suilen [--force]
  python library_manager.py lookup --band raise_a_suilen --list
  python library_manager.py lookup --band raise_a_suilen --title "R·I·O·T"
  python library_manager.py export --band raise_a_suilen --slug riot --chapter ch22 --proj-dir D:\new_live_sub
  python library_manager.py rebuild-index
  python library_manager.py doctor [--strict]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from lcs_common import (
    LIB_ROOT,
    TOOL_ROOT,
    atomic_copy,
    atomic_write_json,
    atomic_write_text,
    chapter_num_from_id,
    ensure_within,
    find_first_existing,
    is_song_chapter,
    load_manifest,
    normalize_chapter_id,
    read_json,
    resolve_dual_day_candidates,
    run_subprocess_utf8,
    validate_safe_slug,
)
from lib_lrc import _TS_TAG_RE as LRC_TS_TAG_RE, resolve_lrc_path
from lib_phonetic import get_kakasi

DEFAULT_LIB_ROOT = LIB_ROOT
CLEAN_LINE_KEYS = ("idx", "ja", "zh", "sung_ja", "type", "style", "speaker", "note")
PROPER_NOUN_ZH_EXEMPT = frozenset({"燐"})
_KANA_RE = re.compile(r"[\u3041-\u3096\u309d-\u309f\u30a1-\u30fa\u30fc-\u30ff]")
_WIN_FONTS_DIR = Path(r"C:\Windows\Fonts")


def norm_key(s: str) -> str:
    nfkc = unicodedata.normalize("NFKC", s or "")
    # Exclude Katakana middle dot (U+30FB '・') and punctuation while preserving kana + prolonged 'ー' (U+30FC)
    return re.sub(r"[^0-9a-z\u3041-\u3096\u30a1-\u30fa\u30fc\u4e00-\u9fff]+", "", nfkc.lower())


def slugify_title(title: str) -> str:
    s = unicodedata.normalize("NFKC", (title or "").strip())
    for sym, rep in (
        ("Ⅲ", "3"), ("Ⅱ", "2"), ("Ⅰ", "1"),
        ("△", "delta"), ("▽", "nabla"), ("×", "x"), ("‘", ""), ("’", ""), ("'", ""),
    ):
        s = s.replace(sym, rep)
    if re.search(r"[\u3041-\u3096\u30a1-\u30fa\u4e00-\u9fff]", s):
        kks = get_kakasi()
        s = " ".join(p["hepburn"] for p in kks.convert(s))
    s = re.sub(r"[^0-9a-zA-Z]+", "_", s).strip("_").lower()
    return re.sub(r"_+", "_", s) or "untitled"


def clean_line(ln: dict[str, Any], new_idx: int) -> dict[str, Any]:
    out: dict[str, Any] = {"idx": new_idx}
    for k in CLEAN_LINE_KEYS:
        if k == "idx":
            continue
        if k in ln and ln[k] is not None and ln[k] != "":
            out[k] = ln[k]
    if "ja" not in out:
        out["ja"] = str(ln.get("ja", ""))
    if "zh" not in out:
        out["zh"] = str(ln.get("zh", ""))
    return out


def merge_list_dedup(existing: list[Any], incoming: list[Any]) -> list[Any]:
    seen: set[str] = set()
    merged: list[Any] = []
    for item in list(existing or []) + list(incoming or []):
        sig = json.dumps(item, ensure_ascii=False, sort_keys=True)
        if sig not in seen:
            seen.add(sig)
            merged.append(item)
    return merged


def _deep_merge_dict(base: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in incoming.items():
        if k not in out or out[k] is None:
            out[k] = v
        elif isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge_dict(out[k], v)
        elif isinstance(out[k], list) and isinstance(v, list):
            out[k] = merge_list_dedup(out[k], v)
        elif v is not None and v != "":
            out[k] = v
    return out


def _merge_style_notes(existing: Any, incoming: Any) -> str:
    clauses: list[str] = []
    seen: set[str] = set()
    for raw in (existing, incoming):
        if raw is None:
            continue
        s = str(raw).strip()
        if not s:
            continue
        for part in re.split(r"[；;]+", s):
            p = part.strip()
            if not p:
                continue
            key = norm_key(p) or p
            if key not in seen:
                seen.add(key)
                clauses.append(p)
    return "；".join(clauses)


def _find_matching_member(members: list[dict[str, Any]], inc: dict[str, Any]) -> dict[str, Any] | None:
    """Match glossary member by normalized (cast_jp, character_stage) union without collapsing empty keys or merging distinct VAs."""
    inc_va = norm_key(str(inc.get("va_id") or ""))
    inc_cast = norm_key(str(inc.get("cast_jp") or ""))
    inc_stage = norm_key(str(inc.get("character_stage") or ""))

    if inc_va:
        for m in members:
            if norm_key(str(m.get("va_id") or "")) == inc_va:
                return m

    if inc_cast:
        for m in members:
            if norm_key(str(m.get("cast_jp") or "")) == inc_cast:
                return m

    if inc_stage:
        for m in members:
            m_cast = norm_key(str(m.get("cast_jp") or ""))
            m_stage = norm_key(str(m.get("character_stage") or ""))
            # Never merge two members with different non-empty VAs (e.g., Roselia gen1 vs current)
            if inc_cast and m_cast and inc_cast != m_cast:
                continue
            if m_stage and m_stage == inc_stage:
                return m
            # Cross-match when one record stored stage/cast in the opposite field
            if not inc_cast and m_cast and m_cast == inc_stage:
                return m

    if inc_cast:
        for m in members:
            m_cast = norm_key(str(m.get("cast_jp") or ""))
            m_stage = norm_key(str(m.get("character_stage") or ""))
            if not m_cast and m_stage and m_stage == inc_cast:
                return m

    return None


def _pick_nonempty(incoming: Any, existing: Any, default: Any = "") -> Any:
    if incoming is not None and incoming != "" and incoming != []:
        return incoming
    if existing is not None and existing != "" and existing != []:
        return existing
    return default


def _merge_member_fields(base: dict[str, Any], inc: dict[str, Any]) -> None:
    base["cast_nicknames"] = merge_list_dedup(
        base.get("cast_nicknames") or [],
        inc.get("cast_nicknames") or [],
    )
    if inc.get("character_nicknames") or base.get("character_nicknames"):
        base["character_nicknames"] = merge_list_dedup(
            base.get("character_nicknames") or [],
            inc.get("character_nicknames") or [],
        )
    for fk in (
        "va_id",
        "speaker_id",
        "era",
        "role",
        "cast_jp",
        "cast_kana",
        "cast_zh",
        "character_stage",
        "character_stage_kana",
        "character_full_jp",
        "character_full_kana",
        "character_full_zh",
        "image_color",
    ):
        val = inc.get(fk)
        if val is not None and val != "":
            base[fk] = val
    merged_notes = _merge_style_notes(base.get("mc_style_notes"), inc.get("mc_style_notes"))
    if merged_notes:
        base["mc_style_notes"] = merged_notes


def merge_glossary(lib_root: Path, band: str, proj_dir: Path) -> Path | None:
    band = validate_safe_slug(band.strip().lower(), label="band")
    src_p = find_first_existing(resolve_dual_day_candidates(proj_dir, ["research/mc_glossary.json"]))
    if src_p is None:
        return None
    inc = read_json(src_p)
    out_p = ensure_within(lib_root / "glossaries" / f"{band}.json", lib_root)

    cur: dict[str, Any] = (
        read_json(out_p)
        if out_p.exists()
        else {
            "band": band,
            "updated_at": "",
            "source_concerts": [],
            "members": [],
            "asr_homophone_traps_rule11": [],
            "band_terms_and_catchphrases": [],
            "sections": {},
        }
    )
    cur.setdefault("source_concerts", [])
    cur.setdefault("members", [])
    cur.setdefault("asr_homophone_traps_rule11", [])
    cur.setdefault("band_terms_and_catchphrases", [])
    cur.setdefault("sections", {})

    if isinstance(inc.get("concert"), dict):
        concert_title = str(inc["concert"].get("title_official") or inc["concert"].get("title") or proj_dir.name)
    else:
        concert_title = str(inc.get("concert") or proj_dir.name)
    if concert_title and concert_title not in cur["source_concerts"]:
        cur["source_concerts"].append(concert_title)

    members: list[dict[str, Any]] = [dict(m) for m in (cur.get("members") or []) if isinstance(m, dict)]
    for m in inc.get("members") or []:
        if not isinstance(m, dict):
            continue
        existing = _find_matching_member(members, m)
        if existing is None:
            new_m = dict(m)
            if "mc_style_notes" in new_m:
                new_m["mc_style_notes"] = _merge_style_notes(None, new_m.get("mc_style_notes"))
            members.append(new_m)
        else:
            _merge_member_fields(existing, m)
    cur["members"] = members

    if isinstance(inc.get("asr_homophone_traps_rule11"), list):
        cur["asr_homophone_traps_rule11"] = merge_list_dedup(
            cur.get("asr_homophone_traps_rule11") or [],
            inc["asr_homophone_traps_rule11"],
        )
    if isinstance(inc.get("band_terms_and_catchphrases"), list):
        cur["band_terms_and_catchphrases"] = merge_list_dedup(
            cur.get("band_terms_and_catchphrases") or [],
            inc["band_terms_and_catchphrases"],
        )

    skip_top = {"concert", "members", "asr_homophone_traps_rule11", "band_terms_and_catchphrases"}
    sections = cur.setdefault("sections", {})
    for k, v in inc.items():
        if k in skip_top:
            continue
        if isinstance(v, list):
            sections[k] = merge_list_dedup(sections.get(k) if isinstance(sections.get(k), list) else [], v)
        elif isinstance(v, dict):
            prev = sections.get(k) if isinstance(sections.get(k), dict) else {}
            sections[k] = _deep_merge_dict(prev, v)
        elif v is not None:
            sections[k] = v

    cur["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(out_p, cur)
    return out_p


def seed_glossary_from_performers(
    lib_root: Path,
    band: str,
    setlist: dict[str, Any],
    concert_name: str,
) -> Path | None:
    band = validate_safe_slug(band.strip().lower(), label="band")
    perfs = setlist.get("performers")
    if not isinstance(perfs, list) or not perfs:
        return None
    out_p = ensure_within(lib_root / "glossaries" / f"{band}.json", lib_root)
    cur: dict[str, Any] = (
        read_json(out_p)
        if out_p.exists()
        else {
            "band": band,
            "updated_at": "",
            "source_concerts": [],
            "members": [],
            "asr_homophone_traps_rule11": [],
            "band_terms_and_catchphrases": [],
            "sections": {},
        }
    )
    cur.setdefault("source_concerts", [])
    if concert_name and concert_name not in cur["source_concerts"]:
        cur["source_concerts"].append(concert_name)

    members: list[dict[str, Any]] = [dict(m) for m in (cur.get("members") or []) if isinstance(m, dict)]
    for pf in perfs:
        if not isinstance(pf, dict):
            continue
        role_raw = str(pf.get("role") or "")
        m_role = re.match(r"^([^(]+?)(?:\s*\(([^)]+)\))?$", role_raw)
        stage_name = m_role.group(1).strip() if m_role else role_raw.strip()
        inst = m_role.group(2).strip() if (m_role and m_role.group(2)) else ""
        cand_m = {
            "role": inst or role_raw.strip(),
            "character_stage": stage_name,
            "cast_jp": str(pf.get("cast_jp") or "").strip(),
            "cast_zh": str(pf.get("cast_zh") or "").strip(),
            "cast_nicknames": [],
        }
        existing = _find_matching_member(members, cand_m)
        if existing is None:
            members.append(cand_m)
        else:
            for fk in ("role", "character_stage", "cast_jp", "cast_zh"):
                if not existing.get(fk) and cand_m.get(fk):
                    existing[fk] = cand_m[fk]

    cur["members"] = members
    cur["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(out_p, cur)
    return out_p


def _verify_song_lrc_on_disk(lib_root: Path, band: str, slug: str, declared_rel: str | None) -> str | None:
    """Verify actual `.lrc` file existence on disk (never blindly trusting `has_lrc`)."""
    cands: list[tuple[Path, str]] = []
    if declared_rel:
        try:
            p_decl = ensure_within(lib_root / declared_rel, lib_root)
            cands.append((p_decl, p_decl.relative_to(lib_root.resolve()).as_posix()))
        except ValueError:
            pass
    try:
        p_std = ensure_within(lib_root / "lrc" / band / f"{slug}.lrc", lib_root)
        cands.append((p_std, f"lrc/{band}/{slug}.lrc"))
    except ValueError:
        pass
    for p, rel in cands:
        try:
            if p.is_file() and p.stat().st_size > 0:
                return rel
        except OSError:
            continue
    return None


def rebuild_index(lib_root: Path) -> dict[str, Any]:
    lib_root = lib_root.resolve()
    songs_root = lib_root / "songs"
    gloss_root = lib_root / "glossaries"
    themes_root = lib_root / "themes"

    # P2 fix: index UNION of bands across songs/, glossaries/, and themes/
    all_bands: set[str] = set()
    if songs_root.exists():
        all_bands.update(p.name for p in songs_root.iterdir() if p.is_dir())
    if gloss_root.exists():
        all_bands.update(p.stem for p in gloss_root.glob("*.json") if p.is_file())
    if themes_root.exists():
        all_bands.update(p.stem for p in themes_root.glob("*.json") if p.is_file())

    bands: dict[str, Any] = {}
    total_songs = 0
    total_lrc = 0

    for band in sorted(all_bands):
        band_dir = songs_root / band
        entries: list[dict[str, Any]] = []
        if band_dir.is_dir():
            for sp in sorted(band_dir.glob("*.json")):
                d = read_json(sp)
                slug = str(d.get("slug") or sp.stem).strip()
                actual_lrc_rel = _verify_song_lrc_on_disk(lib_root, band, slug, d.get("lrc_rel_path"))
                has_lrc = actual_lrc_rel is not None
                total_songs += 1
                if has_lrc:
                    total_lrc += 1
                norm_keys = sorted(
                    {
                        norm_key(slug),
                        norm_key(d.get("title_official") or ""),
                        norm_key(d.get("title_ja") or ""),
                        norm_key(d.get("title_en") or ""),
                        norm_key(d.get("reading") or ""),
                    }
                    - {""}
                )
                entries.append(
                    {
                        "slug": slug,
                        "title_official": d.get("title_official") or d.get("title_ja") or slug,
                        "title_zh": d.get("title_zh") or "",
                        "norm_keys": norm_keys,
                        "line_count": len(d.get("lines") or []),
                        "studio_duration_sec": d.get("studio_duration_sec"),
                        "has_lrc": has_lrc,
                        "song_rel_path": f"songs/{band}/{sp.name}",
                        "lrc_rel_path": actual_lrc_rel,
                        "source_concerts": d.get("source_concerts") or [],
                    }
                )
        gloss_p = gloss_root / f"{band}.json"
        theme_p = themes_root / f"{band}.json"
        bands[band] = {
            "song_count": len(entries),
            "lrc_count": sum(1 for e in entries if e["has_lrc"]),
            "glossary_rel_path": f"glossaries/{band}.json" if gloss_p.is_file() else None,
            "theme_rel_path": f"themes/{band}.json" if theme_p.is_file() else None,
            "songs": entries,
        }

    idx = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "library_root": str(lib_root),
        "total_songs": total_songs,
        "total_lrc": total_lrc,
        "bands": bands,
    }
    atomic_write_json(ensure_within(lib_root / "index.json", lib_root), idx)
    return idx


def _resolve_archive_lrc(proj_dir: Path, lrc_file_raw: Any, slug: str, ch_id: str) -> Path | None:
    """Resolve LRC source under proj/research/lrc, dual-day parent/research/lrc, proj, and parent."""
    cands: list[Path] = []
    if lrc_file_raw:
        lf = Path(str(lrc_file_raw).strip())
        if lf.is_absolute():
            cands.append(lf)
        else:
            cands.extend(
                [
                    proj_dir / "research" / "lrc" / lf,
                    proj_dir.parent / "research" / "lrc" / lf,
                    proj_dir / lf,
                    proj_dir.parent / lf,
                ]
            )
    cands.extend(
        resolve_dual_day_candidates(
            proj_dir,
            [f"research/lrc/{slug}.lrc", f"research/lrc/{ch_id}.lrc"],
        )
    )
    for p in cands:
        try:
            if p.is_file() and p.stat().st_size > 20:
                return p
        except OSError:
            continue
    return None


def cmd_archive(args: argparse.Namespace) -> int:
    proj_dir = args.proj_dir.resolve()
    lib_root = args.lib_root.resolve()
    band = validate_safe_slug(args.band.strip().lower(), label="band")
    force = bool(getattr(args, "force", False))

    setlist_p = find_first_existing(resolve_dual_day_candidates(proj_dir, ["research/setlist.json"]))
    if setlist_p is None:
        raise FileNotFoundError(f"Missing research/setlist.json under {proj_dir} (or parent {proj_dir.parent})")
    setlist = read_json(setlist_p)
    c_raw = setlist.get("concert")
    concert_name = (
        str(c_raw.get("title") or c_raw.get("title_official") or proj_dir.name)
        if isinstance(c_raw, dict)
        else str(c_raw or proj_dir.name)
    )

    songs_dir = ensure_within(lib_root / "songs" / band, lib_root)
    lrc_dir = ensure_within(lib_root / "lrc" / band, lib_root)
    songs_dir.mkdir(parents=True, exist_ok=True)
    lrc_dir.mkdir(parents=True, exist_ok=True)

    song_entries = list(setlist.get("songs") or [])
    if not song_entries and isinstance(setlist.get("chapters"), list):
        song_entries = [
            c
            for c in setlist["chapters"]
            if "song" in str(c.get("type", "")).lower() or bool(c.get("setlist_number") or c.get("setlist_no"))
        ]

    archived = 0
    lrc_copied = 0
    gloss_p: Path | None = None
    seen_slugs: dict[str, str] = {}

    try:
        for s in song_entries:
            ch_id = str(s.get("chapter_id") or "").strip()
            if not ch_id and s.get("chapter") is not None:
                cnum = chapter_num_from_id(s.get("chapter"))
                ch_id = f"ch{cnum:02d}" if cnum is not None else str(s["chapter"]).strip()
            if not ch_id:
                print(f"[warn] Skip song entry without chapter_id: {s.get('slug') or s.get('title_jp')}", file=sys.stderr)
                continue

            bi_p = find_first_existing(resolve_dual_day_candidates(proj_dir, [f"translations/{ch_id}_bilingual.json"]))
            if bi_p is None:
                print(f"[warn] Skip {s.get('slug') or s.get('title_jp') or ch_id}: missing translations/[songs/]{ch_id}_bilingual.json", file=sys.stderr)
                continue

            bi = read_json(bi_p)
            title_off = str(
                s.get("title_official") or s.get("title_jp") or bi.get("title_ja") or bi.get("title_jp") or ch_id
            ).strip()
            raw_slug = str(s.get("slug") or bi.get("slug") or slugify_title(title_off)).strip().lower()
            slug = validate_safe_slug(raw_slug, label="slug")

            if slug in seen_slugs:
                if not force:
                    print(
                        f"[warn] Duplicate slug {slug!r} in setlist ({ch_id} collides with {seen_slugs[slug]}); "
                        "skipping to prevent overwrite (pass --force to override).",
                        file=sys.stderr,
                    )
                    continue
                print(
                    f"[warn] Duplicate slug {slug!r} in setlist ({ch_id} overwrites {seen_slugs[slug]} due to --force).",
                    file=sys.stderr,
                )
            seen_slugs[slug] = ch_id

            cleaned_lines = [clean_line(ln, idx) for idx, ln in enumerate(bi.get("lines") or [])]

            out_song_p = ensure_within(songs_dir / f"{slug}.json", lib_root)
            prev: dict[str, Any] = read_json(out_song_p) if out_song_p.exists() else {}
            prev_sources = list(prev.get("source_concerts") or [])
            if concert_name and concert_name not in prev_sources:
                prev_sources.append(concert_name)

            # Non-destructive protection of longer/verified existing lines unless --force
            prev_lines = prev.get("lines") if isinstance(prev.get("lines"), list) else []
            final_lines = cleaned_lines
            if prev_lines and not force:
                if len(prev_lines) > len(cleaned_lines) or (prev.get("verified") and len(cleaned_lines) == 0):
                    print(
                        f"[warn] Preserving existing longer/verified lines for {band}/{slug} "
                        f"({len(prev_lines)} existing vs {len(cleaned_lines)} incoming; pass --force to overwrite).",
                        file=sys.stderr,
                    )
                    final_lines = prev_lines

            src_lrc = _resolve_archive_lrc(proj_dir, s.get("lrc_file"), slug, ch_id)
            dst_lrc = ensure_within(lrc_dir / f"{slug}.lrc", lib_root)
            has_lrc = dst_lrc.is_file() and dst_lrc.stat().st_size > 0
            if src_lrc is not None:
                atomic_copy(src_lrc, dst_lrc)
                has_lrc = True
                lrc_copied += 1

            bi_cred = bi.get("credits") if isinstance(bi.get("credits"), dict) else {}
            lyricist = str(_pick_nonempty(s.get("lyricist") or bi_cred.get("lyricist"), prev.get("lyricist"), ""))
            composer = str(_pick_nonempty(s.get("composer") or bi_cred.get("composer"), prev.get("composer"), ""))
            arranger = str(_pick_nonempty(s.get("arranger") or bi_cred.get("arranger"), prev.get("arranger"), ""))
            credits_zh = str(_pick_nonempty(bi.get("credits_zh"), prev.get("credits_zh"), ""))
            if not credits_zh and (lyricist or composer or arranger):
                parts_c = []
                if lyricist:
                    parts_c.append(f"作词：{lyricist}")
                if composer:
                    parts_c.append(f"作曲：{composer}")
                if arranger:
                    parts_c.append(f"编曲：{arranger}")
                credits_zh = " / ".join(parts_c)

            reading_val = str(
                _pick_nonempty(bi.get("reading") or s.get("reading"), prev.get("reading"), "")
            ).strip()
            reading_hints = merge_list_dedup(
                prev.get("reading_hints") or [],
                s.get("reading_hints") or bi.get("reading_hints") or [],
            )
            sfx_events = _pick_nonempty(bi.get("sfx_events"), prev.get("sfx_events"), [])

            record: dict[str, Any] = {
                "band": band,
                "slug": slug,
                "title_official": title_off,
                "title_ja": str(_pick_nonempty(bi.get("title_ja") or bi.get("title_jp"), prev.get("title_ja"), title_off)),
            }
            if reading_val:
                record["reading"] = reading_val
            record.update(
                {
                    "title_zh": str(_pick_nonempty(bi.get("title_zh") or s.get("title_zh"), prev.get("title_zh"), "")),
                    "title_en": str(_pick_nonempty(s.get("title_en") or bi.get("title_en"), prev.get("title_en"), "")),
                    "lyricist": lyricist,
                    "composer": composer,
                    "arranger": arranger,
                    "credits_zh": credits_zh,
                    "release": str(_pick_nonempty(s.get("release"), prev.get("release"), "")),
                    "tie_in": str(_pick_nonempty(s.get("tie_in"), prev.get("tie_in"), "")),
                    "studio_duration_sec": _pick_nonempty(s.get("studio_duration_sec"), prev.get("studio_duration_sec"), None),
                    "is_cover": bool(s.get("is_cover", prev.get("is_cover", False))),
                    "original_artist": str(_pick_nonempty(s.get("original_artist"), prev.get("original_artist"), "")),
                    "lrclib_id": _pick_nonempty(s.get("lrclib_id"), prev.get("lrclib_id"), None),
                    "reading_hints": reading_hints,
                    "line_count": len(final_lines),
                    "sfx_events": sfx_events,
                    "lines": final_lines,
                    "has_lrc": has_lrc,
                    "lrc_rel_path": f"lrc/{band}/{slug}.lrc" if has_lrc else None,
                    "source_concerts": prev_sources,
                    "archived_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
            if prev.get("verified"):
                record["verified"] = True

            atomic_write_json(out_song_p, record)
            archived += 1

        gloss_p = merge_glossary(lib_root, band, proj_dir) or seed_glossary_from_performers(
            lib_root, band, setlist, concert_name
        )
    finally:
        idx = rebuild_index(lib_root)

    print(
        f"[library] Archived {archived} songs ({lrc_copied} LRCs) from '{concert_name}' into band='{band}' | "
        f"glossary={'OK' if gloss_p else 'NONE'} | library totals: {idx['total_songs']} songs, {idx['total_lrc']} LRCs"
    )
    return 0


def cmd_lookup(args: argparse.Namespace) -> int:
    lib_root = args.lib_root.resolve()
    idx_p = ensure_within(lib_root / "index.json", lib_root)
    if not idx_p.exists():
        print("[library] No index.json found.", file=sys.stderr)
        return 1
    idx = read_json(idx_p)
    bands = [validate_safe_slug(args.band.strip().lower(), label="band")] if args.band else sorted(idx["bands"].keys())

    if args.list:
        for b in bands:
            bi = idx["bands"].get(b)
            if not bi:
                continue
            print(f"=== {b} ({bi['song_count']} songs, {bi['lrc_count']} LRCs) ===")
            for s in bi["songs"]:
                lrc_flag = "LRC" if s["has_lrc"] else "NO-LRC"
                print(f"  {s['slug']:26s} | {s['line_count']:3d}L | {lrc_flag:6s} | {s['title_official']}")
        return 0

    q = norm_key(args.title or args.slug or "")
    if not q:
        print("[library] Query is empty or contains only punctuation/symbols; pass --title, --slug, or --list.", file=sys.stderr)
        return 2

    hits = []
    for b in bands:
        for s in idx["bands"].get(b, {}).get("songs", []):
            norm_keys = s.get("norm_keys") or []
            if q == norm_key(s["slug"]) or q in norm_keys or any(q in k for k in norm_keys):
                hits.append((b, s))
    print(json.dumps([{"band": b, **s} for b, s in hits], ensure_ascii=False, indent=2))
    return 0 if hits else 2


def cmd_export(args: argparse.Namespace) -> int:
    lib_root = args.lib_root.resolve()
    band = validate_safe_slug(args.band.strip().lower(), label="band")
    slug = validate_safe_slug(args.slug.strip(), label="slug")
    song_p = ensure_within(lib_root / "songs" / band / f"{slug}.json", lib_root)
    if not song_p.exists():
        raise FileNotFoundError(f"Not in library: {song_p}")
    d = read_json(song_p)

    proj = args.proj_dir.resolve()
    ch_id = validate_safe_slug(args.chapter.strip(), label="chapter")
    ch_num = chapter_num_from_id(ch_id) or 0

    trans_dir = proj / "translations"
    align_ja_dir = trans_dir / "align_ja"
    lrc_dir = proj / "research" / "lrc"
    trans_dir.mkdir(parents=True, exist_ok=True)
    align_ja_dir.mkdir(parents=True, exist_ok=True)
    lrc_dir.mkdir(parents=True, exist_ok=True)

    lines = d.get("lines") or []
    rec_slug = validate_safe_slug(str(d.get("slug") or slug).strip(), label="slug")
    bi_out: dict[str, Any] = {
        "chapter": ch_id,
        "chapter_num": ch_num,
        "slug": rec_slug,
        "title_ja": d.get("title_ja") or d.get("title_official") or rec_slug,
        "title_zh": d.get("title_zh", ""),
    }
    if d.get("reading"):
        bi_out["reading"] = d["reading"]
    if d.get("title_en"):
        bi_out["title_en"] = d["title_en"]
    for ck in ("lyricist", "composer", "arranger"):
        if d.get(ck):
            bi_out[ck] = d[ck]
    if d.get("lyricist") or d.get("composer") or d.get("arranger"):
        bi_out["credits"] = {
            k: d.get(k, "") for k in ("lyricist", "composer", "arranger") if d.get(k)
        }
    bi_out["credits_zh"] = d.get("credits_zh", "")
    if d.get("studio_duration_sec") is not None:
        bi_out["studio_duration_sec"] = d["studio_duration_sec"]
    if d.get("reading_hints"):
        bi_out["reading_hints"] = d["reading_hints"]
    bi_out["line_count"] = len(lines)
    bi_out["sfx_events"] = d.get("sfx_events", [])
    bi_out["lines"] = lines

    atomic_write_json(trans_dir / f"{ch_id}_bilingual.json", bi_out)

    # P2 fix: skip type == "sfx" when writing align_ja/{ch_id}.txt (matches align_lyrics.py)
    align_lines = [
        str(ln.get("sung_ja") or ln.get("ja", ""))
        for ln in lines
        if ln.get("type") != "sfx"
    ]
    atomic_write_text(align_ja_dir / f"{ch_id}.txt", "\n".join(align_lines) + ("\n" if align_lines else ""))

    lrc_status = "none"
    if d.get("lrc_rel_path"):
        src_lrc = ensure_within(lib_root / str(d["lrc_rel_path"]), lib_root)
        if src_lrc.is_file():
            dst_lrc = lrc_dir / f"{rec_slug}.lrc"
            atomic_copy(src_lrc, dst_lrc)
            lrc_status = str(dst_lrc)

    print(f"[library] Exported {band}/{slug} -> {ch_id} ({len(lines)} lines, lrc={lrc_status})")
    return 0


def cmd_rebuild_index(args: argparse.Namespace) -> int:
    lib_root = args.lib_root.resolve()
    idx = rebuild_index(lib_root)
    print(
        f"[library] Rebuilt {lib_root / 'index.json'} | "
        f"bands={len(idx['bands'])}, songs={idx['total_songs']}, lrc={idx['total_lrc']}"
    )
    return 0


# ---------------------------------------------------------------------------
# Environment & Library Health Doctor (`library_manager.py doctor [--strict]`)
# ---------------------------------------------------------------------------
def _check_zh_string(text: str, cc: Any) -> list[str]:
    """Validate Simplified Chinese text using OpenCC t2s + kana block + PROPER_NOUN_ZH_EXEMPT."""
    issues: list[str] = []
    if not text:
        return issues
    kana = sorted(set(_KANA_RE.findall(text)))
    if kana:
        issues.append(f"kana={''.join(kana)}")
    if cc is not None:
        masked = "".join("\ue000" if ch in PROPER_NOUN_ZH_EXEMPT else ch for ch in text)
        conv = cc.convert(masked)
        if conv != masked:
            diffs = [f"{a}->{b}" for a, b in zip(masked, conv) if a != b]
            if not diffs:
                diffs = [f"{masked!r}->{conv!r}"]
            issues.append(f"trad({', '.join(diffs[:6])})")
    return issues


def _probe_python_packages(py_exe: Path, packages: list[str]) -> tuple[list[str], list[str], str | None]:
    """Check package importability in a target Python executable via `-B -c`."""
    if not py_exe.is_file():
        return [], list(packages), f"python executable not found: {py_exe}"
    code = (
        "import importlib, json\n"
        f"pkgs = {packages!r}\n"
        "ok, bad = [], []\n"
        "for p in pkgs:\n"
        "    try:\n"
        "        importlib.import_module(p)\n"
        "        ok.append(p)\n"
        "    except Exception as e:\n"
        "        bad.append(f'{p}: {type(e).__name__}: {e}')\n"
        "print(json.dumps({'ok': ok, 'bad': bad}, ensure_ascii=False))\n"
    )
    try:
        proc = run_subprocess_utf8(
            [str(py_exe), "-B", "-c", code],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except Exception as exc:
        return [], list(packages), f"failed to invoke {py_exe}: {exc}"
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        return [], list(packages), f"exit {proc.returncode}: {err[-1] if err else 'unknown error'}"
    try:
        lines = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()]
        res = json.loads(lines[-1])
        return list(res.get("ok") or []), list(res.get("bad") or []), None
    except Exception as exc:
        return [], list(packages), f"could not parse probe output: {exc}"


def cmd_doctor(args: argparse.Namespace) -> int:
    lib_root = args.lib_root.resolve()
    tool_root = TOOL_ROOT.resolve()
    strict = bool(getattr(args, "strict", False))

    checks: list[tuple[str, str, str]] = []  # (name, status: PASS|WARN|FAIL, detail)
    errors: list[str] = []
    warnings: list[str] = []

    def _record(name: str, status: str, detail: str) -> None:
        checks.append((name, status, detail))
        if status == "FAIL":
            errors.append(f"{name}: {detail}")
        elif status == "WARN":
            warnings.append(f"{name}: {detail}")

    # 1. venv & venv_rocm Python + required packages
    venv_candidates = [
        tool_root / "venv" / "Scripts" / "python.exe",
        tool_root / "venv" / "bin" / "python",
        Path(sys.executable),
    ]
    venv_py = next((p for p in venv_candidates if p.is_file()), Path(sys.executable))
    venv_pkgs = ["opencc", "faster_whisper", "sudachipy", "fontTools", "PIL", "soundfile", "numpy"]
    ok_v, bad_v, err_v = _probe_python_packages(venv_py, venv_pkgs)
    if err_v:
        _record("env.venv", "FAIL", err_v)
    elif bad_v:
        _record("env.venv", "FAIL", f"missing/broken ({len(bad_v)}): {'; '.join(bad_v[:4])}")
    else:
        _record("env.venv", "PASS", f"{len(ok_v)}/{len(venv_pkgs)} packages OK")

    rocm_dir = tool_root / "venv_rocm"
    rocm_py = rocm_dir / "Scripts" / "python.exe"
    rocm_pkgs = ["audio_separator", "torch"]
    if rocm_dir.exists():
        ok_r, bad_r, err_r = _probe_python_packages(rocm_py, rocm_pkgs)
        if err_r:
            _record("env.venv_rocm", "FAIL", err_r)
        elif bad_r:
            _record("env.venv_rocm", "FAIL", f"missing/broken ({len(bad_r)}): {'; '.join(bad_r[:4])}")
        else:
            _record("env.venv_rocm", "PASS", f"{len(ok_r)}/{len(rocm_pkgs)} packages OK")
    else:
        _record("env.venv_rocm", "WARN", f"not present at {rocm_dir}")

    # 2. Themes parse & C:\Windows\Fonts win_src existence
    themes_dir = lib_root / "themes"
    theme_files = sorted(themes_dir.glob("*.json")) if themes_dir.is_dir() else []
    theme_errs: list[str] = []
    font_checked = 0
    for tp in theme_files:
        try:
            td = read_json(tp)
        except Exception as exc:
            theme_errs.append(f"{tp.name}: JSON parse error ({exc})")
            continue
        faces = (td.get("fonts") or {}).get("faces") or []
        for face in faces:
            win_src = str(face.get("win_src") or "").strip()
            if not win_src:
                theme_errs.append(f"{tp.name}: face missing win_src ({face.get('ttf_name')})")
                continue
            font_checked += 1
            if not (_WIN_FONTS_DIR / win_src).is_file():
                theme_errs.append(f"{tp.name}: missing font C:\\Windows\\Fonts\\{win_src}")
    if not theme_files:
        _record("themes.fonts", "WARN", f"no theme JSON files found in {themes_dir}")
    elif theme_errs:
        _record("themes.fonts", "FAIL", f"{len(theme_errs)} error(s): {'; '.join(theme_errs[:5])}")
    else:
        _record("themes.fonts", "PASS", f"{len(theme_files)} themes parsed, {font_checked} Windows fonts verified")

    # 3. library/index.json matches disk (songs/, lrc/, glossaries/, themes/, 0 broken *_rel_path)
    idx_p = lib_root / "index.json"
    idx_errs: list[str] = []
    if not idx_p.is_file():
        idx_errs.append("index.json missing (run `library_manager.py rebuild-index`)")
    else:
        try:
            idx = read_json(idx_p)
        except Exception as exc:
            idx_errs.append(f"index.json parse error: {exc}")
            idx = None
        if isinstance(idx, dict):
            idx_bands = idx.get("bands") or {}
            disk_bands: set[str] = set()
            if (lib_root / "songs").is_dir():
                disk_bands.update(p.name for p in (lib_root / "songs").iterdir() if p.is_dir())
            if (lib_root / "glossaries").is_dir():
                disk_bands.update(p.stem for p in (lib_root / "glossaries").glob("*.json") if p.is_file())
            if themes_dir.is_dir():
                disk_bands.update(p.stem for p in themes_dir.glob("*.json") if p.is_file())

            missing_bands = sorted(disk_bands - set(idx_bands.keys()))
            extra_bands = sorted(set(idx_bands.keys()) - disk_bands)
            if missing_bands:
                idx_errs.append(f"unindexed bands on disk: {missing_bands}")
            if extra_bands:
                idx_errs.append(f"stale bands in index.json: {extra_bands}")

            for b, bi in sorted(idx_bands.items()):
                for rel_k in ("glossary_rel_path", "theme_rel_path"):
                    rv = bi.get(rel_k)
                    if rv:
                        try:
                            rp = ensure_within(lib_root / rv, lib_root)
                            if not rp.is_file():
                                idx_errs.append(f"{b}.{rel_k} missing on disk: {rv}")
                        except ValueError as exc:
                            idx_errs.append(f"{b}.{rel_k} unsafe path: {exc}")
                # Verify expected glossary/theme presence matches index
                if (lib_root / "glossaries" / f"{b}.json").is_file() and not bi.get("glossary_rel_path"):
                    idx_errs.append(f"{b}: glossary exists on disk but glossary_rel_path is null")
                if (themes_dir / f"{b}.json").is_file() and not bi.get("theme_rel_path"):
                    idx_errs.append(f"{b}: theme exists on disk but theme_rel_path is null")

                disk_songs = (
                    {p.stem for p in (lib_root / "songs" / b).glob("*.json")}
                    if (lib_root / "songs" / b).is_dir()
                    else set()
                )
                idx_song_files: set[str] = set()
                for s in bi.get("songs") or []:
                    s_rel = s.get("song_rel_path")
                    if not s_rel:
                        idx_errs.append(f"{b}/{s.get('slug')}: missing song_rel_path")
                    else:
                        try:
                            sp = ensure_within(lib_root / s_rel, lib_root)
                            idx_song_files.add(sp.stem)
                            if not sp.is_file():
                                idx_errs.append(f"broken song_rel_path: {s_rel}")
                        except ValueError as exc:
                            idx_errs.append(f"unsafe song_rel_path {s_rel}: {exc}")
                    l_rel = s.get("lrc_rel_path")
                    if l_rel:
                        try:
                            lp = ensure_within(lib_root / l_rel, lib_root)
                            if not lp.is_file():
                                idx_errs.append(f"broken lrc_rel_path: {l_rel}")
                        except ValueError as exc:
                            idx_errs.append(f"unsafe lrc_rel_path {l_rel}: {exc}")
                    elif s.get("has_lrc"):
                        idx_errs.append(f"{b}/{s.get('slug')}: has_lrc=True but lrc_rel_path is null")
                    # Check if disk has LRC that index missed
                    std_lrc = lib_root / "lrc" / b / f"{s.get('slug')}.lrc"
                    if std_lrc.is_file() and std_lrc.stat().st_size > 0 and not s.get("has_lrc"):
                        idx_errs.append(f"{b}/{s.get('slug')}: LRC exists on disk but index has_lrc=False")
                missing_songs = sorted(disk_songs - idx_song_files)
                if missing_songs:
                    idx_errs.append(f"{b}: unindexed song JSONs: {missing_songs[:5]}")

    if idx_errs:
        _record("library.index", "FAIL", f"{len(idx_errs)} issue(s): {'; '.join(idx_errs[:5])}")
    else:
        _record(
            "library.index",
            "PASS",
            f"{len(idx.get('bands', {}))} bands, {idx.get('total_songs', 0)} songs, {idx.get('total_lrc', 0)} LRCs synced",
        )

    # 4. Chinese text check (OpenCC t2s + kana block + PROPER_NOUN_ZH_EXEMPT = {"燐"})
    cc = None
    opencc_err = None
    try:
        import opencc  # type: ignore[import-not-found]

        cc = opencc.OpenCC("t2s")
    except Exception as exc:
        opencc_err = str(exc)

    zh_issues: list[str] = []
    zh_checked = 0

    def _audit_zh(loc: str, val: Any) -> None:
        nonlocal zh_checked
        if not val:
            return
        s = str(val).strip()
        if not s:
            return
        zh_checked += 1
        probs = _check_zh_string(s, cc)
        if probs:
            zh_issues.append(f"{loc}={s!r} ({'; '.join(probs)})")

    # 4a. library/glossaries/*.json
    gloss_dir = lib_root / "glossaries"
    if gloss_dir.is_dir():
        for gp in sorted(gloss_dir.glob("*.json")):
            try:
                gd = read_json(gp)
            except Exception as exc:
                zh_issues.append(f"glossaries/{gp.name}: JSON parse error ({exc})")
                continue
            for mi, mem in enumerate(gd.get("members") or []):
                if not isinstance(mem, dict):
                    continue
                mlbl = f"glossaries/{gp.name}:members[{mi}]"
                _audit_zh(f"{mlbl}.cast_zh", mem.get("cast_zh"))
                _audit_zh(f"{mlbl}.character_full_zh", mem.get("character_full_zh"))
                for ni, nk in enumerate(mem.get("cast_nicknames") or []):
                    if isinstance(nk, dict):
                        _audit_zh(f"{mlbl}.cast_nicknames[{ni}].zh", nk.get("zh"))
                for ni, nk in enumerate(mem.get("character_nicknames") or []):
                    if isinstance(nk, dict):
                        _audit_zh(f"{mlbl}.character_nicknames[{ni}].zh", nk.get("zh"))
            for ti, tr in enumerate(gd.get("asr_homophone_traps_rule11") or []):
                if isinstance(tr, dict):
                    raw_czh = str(tr.get("correct_zh") or tr.get("zh") or "").strip()
                    raw_cjp = str(tr.get("correct_jp") or "").strip()
                    if raw_czh and raw_cjp and "/" in raw_czh:
                        parts = [p.strip() for p in raw_czh.split("/") if p.strip() and p.strip() != raw_cjp]
                        raw_czh = " / ".join(parts)
                    _audit_zh(f"glossaries/{gp.name}:traps[{ti}].correct_zh", raw_czh)
            for bi, term in enumerate(gd.get("band_terms_and_catchphrases") or []):
                if isinstance(term, dict):
                    _audit_zh(f"glossaries/{gp.name}:terms[{bi}].zh", term.get("zh"))

    # 4b. library/themes/*.json (members.*.display_zh)
    for tp in theme_files:
        try:
            td = read_json(tp)
        except Exception:
            continue
        members_obj = td.get("members")
        if isinstance(members_obj, dict):
            for mk, mv in members_obj.items():
                if isinstance(mv, dict):
                    _audit_zh(f"themes/{tp.name}:members.{mk}.display_zh", mv.get("display_zh"))

    # 4c. library/voices/bands.json (vas.*.name_zh / va_zh & bands.*.members[].character_zh / va_zh)
    voices_bands_p = lib_root / "voices" / "bands.json"
    if voices_bands_p.is_file():
        try:
            vb = read_json(voices_bands_p)
            for vk, vv in (vb.get("vas") or {}).items():
                if isinstance(vv, dict):
                    _audit_zh(f"voices/bands.json:vas.{vk}.name_zh", vv.get("name_zh") or vv.get("va_zh"))
            for bk, bv in (vb.get("bands") or {}).items():
                if isinstance(bv, dict):
                    for mi, mem in enumerate(bv.get("members") or []):
                        if isinstance(mem, dict):
                            _audit_zh(f"voices/bands.json:bands.{bk}.members[{mi}].character_zh", mem.get("character_zh"))
                            _audit_zh(f"voices/bands.json:bands.{bk}.members[{mi}].va_zh", mem.get("va_zh"))
        except Exception as exc:
            zh_issues.append(f"voices/bands.json: JSON parse error ({exc})")

    if opencc_err:
        _record("zh.text_gate", "FAIL", f"opencc unavailable ({opencc_err})")
    elif zh_issues:
        _record("zh.text_gate", "FAIL", f"{len(zh_issues)} violation(s) across {zh_checked} fields: {'; '.join(zh_issues[:5])}")
    else:
        _record("zh.text_gate", "PASS", f"{zh_checked} ZH fields passed OpenCC t2s + kana gate")

    # 5. Orphaned .pyc files in scripts/__pycache__/
    scripts_dir = tool_root / "scripts"
    pycache_dir = scripts_dir / "__pycache__"
    orphans: list[str] = []
    if pycache_dir.is_dir():
        for pyc in sorted(pycache_dir.glob("*.pyc")):
            mod_name = pyc.name.split(".", 1)[0]
            if not (scripts_dir / f"{mod_name}.py").is_file():
                orphans.append(pyc.name)
    if orphans:
        _record("scripts.pycache", "WARN", f"{len(orphans)} orphaned .pyc file(s): {', '.join(orphans[:6])}")
    else:
        _record("scripts.pycache", "PASS", "0 orphaned .pyc files")

    # Print crisp summary table
    print("=== Live Concert Subtitler Doctor ===")
    print(f"Tool Root   : {tool_root}")
    print(f"Library Root: {lib_root}")
    print("-" * 76)
    print(f"{'CHECK':20s} | {'STATUS':6s} | DETAIL")
    print("-" * 76)
    for name, status, detail in checks:
        print(f"{name:20s} | {status:6s} | {detail}")
    print("-" * 76)
    print(f"Summary: {len(checks)} checks | {len(errors)} error(s) | {len(warnings)} warning(s) | strict={strict}")

    if errors:
        return 1
    if strict and warnings:
        return 1
    return 0


# ---------------------------------------------------------------------------
# Opt 5: Automated LRCLIB Fetch (`fetch-lrc`) & Strict Song Prep (`prepare-song`)
# ---------------------------------------------------------------------------
LRCLIB_SEARCH_URL = "https://lrclib.net/api/search"
LRCLIB_USER_AGENT = "live-concert-subtitler/1.0 (https://github.com/live-concert-subtitler)"
_SFX_PREFIX_RE = re.compile(r"^(?:\[sfx\]|sfx:)\s*(.+)$", re.IGNORECASE)


def _count_lrc_timestamp_lines(lrc_text: str) -> int:
    """Count non-empty timestamped lyric lines matching `lib_lrc` timestamp syntax."""
    count = 0
    for raw in (lrc_text or "").splitlines():
        rest = raw.strip()
        if not rest:
            continue
        ts_hits = 0
        while True:
            m = LRC_TS_TAG_RE.match(rest)
            if not m:
                break
            ts_hits += 1
            rest = rest[m.end() :]
        if ts_hits > 0 and rest.strip():
            count += ts_hits
    return count


def _parse_pos_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool) or val == "":
        return None
    try:
        v = float(val)
        return v if (math.isfinite(v) and v > 0.0) else None
    except (TypeError, ValueError):
        return None


def pick_best_lrclib_candidate(
    candidates: list[dict[str, Any]],
    target_dur: float | None = None,
    duration_tol: float = 15.0,
) -> dict[str, Any] | None:
    """Select the best LRCLIB search candidate with valid `syncedLyrics`.

    When `target_dur` is known (> 0), selects the candidate with valid
    timestamped `syncedLyrics` whose `duration` is closest to `target_dur`
    within `duration_tol` seconds (rejecting candidates whose numeric duration
    falls outside `duration_tol`). When `target_dur` is omitted, prefers the
    valid candidate with the most timestamped lines.
    """
    if not isinstance(candidates, list) or not candidates:
        return None

    t_dur = _parse_pos_float(target_dur)
    tol = max(0.0, float(duration_tol))

    valid_with_dur: list[tuple[float, int, int, dict[str, Any]]] = []
    valid_no_dur: list[tuple[int, int, dict[str, Any]]] = []
    saw_numeric_dur = False

    for idx, cand in enumerate(candidates):
        if not isinstance(cand, dict):
            continue
        synced = cand.get("syncedLyrics")
        if not isinstance(synced, str) or not synced.strip():
            continue
        n_lines = _count_lrc_timestamp_lines(synced)
        if n_lines <= 0:
            continue

        c_dur = _parse_pos_float(cand.get("duration"))
        if t_dur is not None:
            if c_dur is not None:
                saw_numeric_dur = True
                diff = abs(c_dur - t_dur)
                if diff <= tol:
                    valid_with_dur.append((diff, -n_lines, idx, cand))
            else:
                valid_no_dur.append((-n_lines, idx, cand))
        else:
            valid_no_dur.append((-n_lines, idx, cand))

    if t_dur is not None:
        if valid_with_dur:
            valid_with_dur.sort(key=lambda x: (x[0], x[1], x[2]))
            return valid_with_dur[0][3]
        if saw_numeric_dur:
            return None

    if valid_no_dur:
        valid_no_dur.sort(key=lambda x: (x[0], x[1]))
        return valid_no_dur[0][2]
    return None


def _resolve_band_display_name(lib_root: Path, band: str | None) -> str:
    if not band:
        return ""
    bkey = band.strip().lower()
    voices_p = lib_root / "voices" / "bands.json"
    if voices_p.is_file():
        try:
            vb = read_json(voices_p)
            for k, info in (vb.get("bands") or {}).items():
                if not isinstance(info, dict):
                    continue
                aliases = {k.lower()} | {str(a).strip().lower() for a in (info.get("aliases") or [])}
                if bkey in aliases:
                    return str(info.get("display_name") or "").strip()
        except Exception:
            pass
    theme_p = lib_root / "themes" / f"{bkey}.json"
    if theme_p.is_file():
        try:
            td = read_json(theme_p)
            return str(td.get("display_name") or "").strip()
        except Exception:
            pass
    return ""


def _query_lrclib(track_name: str, artist_name: str = "", timeout: float = 10.0) -> list[dict[str, Any]]:
    params: dict[str, str] = {"track_name": track_name}
    if artist_name.strip():
        params["artist_name"] = artist_name.strip()
    url = f"{LRCLIB_SEARCH_URL}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": LRCLIB_USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    data = json.loads(raw)
    return data if isinstance(data, list) else []


def cmd_fetch_lrc(args: argparse.Namespace) -> int:
    proj_dir = args.proj_dir.resolve()
    lib_root = args.lib_root.resolve()
    force = bool(getattr(args, "force", False))

    setlist_p = args.setlist.resolve() if args.setlist else find_first_existing(
        resolve_dual_day_candidates(proj_dir, ["research/setlist.json"])
    )
    songs: list[dict[str, Any]] = []
    inferred_band = (args.band or "").strip()

    if setlist_p is not None and setlist_p.is_file():
        sl = read_json(setlist_p)
        if not inferred_band:
            inferred_band = str(sl.get("band") or "").strip()
        songs = [s for s in (sl.get("songs") or []) if isinstance(s, dict)]
        if not songs and isinstance(sl.get("chapters"), list):
            songs = [
                c
                for c in sl["chapters"]
                if isinstance(c, dict)
                and (is_song_chapter(c) or bool(c.get("setlist_number") or c.get("setlist_no")))
            ]
    else:
        manifest, _ = load_manifest(proj_dir)
        if not inferred_band:
            inferred_band = str(manifest.get("band") or "").strip()
        songs = [c for c in (manifest.get("chapters") or []) if isinstance(c, dict) and is_song_chapter(c)]

    if not songs:
        print(f"[fetch-lrc] No song entries found under {proj_dir}.", file=sys.stderr)
        return 1

    ch_filter: set[str] | None = None
    if args.chapters:
        ch_filter = {
            normalize_chapter_id(tok) or tok.strip().lower()
            for tok in args.chapters.split(",")
            if tok.strip()
        }

    artist = (args.artist or _resolve_band_display_name(lib_root, inferred_band)).strip()
    lrc_dir = ensure_within(proj_dir / "research" / "lrc", proj_dir)
    lrc_dir.mkdir(parents=True, exist_ok=True)

    fetched = 0
    skipped = 0
    not_found = 0
    errors = 0

    for s in songs:
        raw_ch = str(s.get("chapter_id") or s.get("id") or s.get("chapter") or "").strip()
        ch_id = normalize_chapter_id(raw_ch) or raw_ch
        if ch_filter is not None and ch_id.lower() not in ch_filter and raw_ch.lower() not in ch_filter:
            continue

        title = str(s.get("title_official") or s.get("title_jp") or s.get("title_ja") or s.get("title") or "").strip()
        if not title:
            print(f"[fetch-lrc] Skip {ch_id or '?'}: missing song title", file=sys.stderr)
            continue

        raw_slug = str(s.get("slug") or slugify_title(title)).strip().lower()
        slug = validate_safe_slug(raw_slug, label="slug")
        target_dur = _parse_pos_float(s.get("studio_duration_sec") or s.get("duration_sec"))

        if not force:
            existing = resolve_lrc_path(proj_dir, ch_id, ch_meta=s, slug=slug)
            if existing is not None and existing.is_file() and existing.stat().st_size > 0:
                print(f"[fetch-lrc] SKIP {ch_id or slug} ({title}): existing LRC at {existing}")
                skipped += 1
                continue

        try:
            cands = _query_lrclib(title, artist_name=artist, timeout=args.timeout)
            best = pick_best_lrclib_candidate(cands, target_dur=target_dur, duration_tol=args.duration_tol)
            if best is None and artist and target_dur is not None:
                cands_broad = _query_lrclib(title, artist_name="", timeout=args.timeout)
                best = pick_best_lrclib_candidate(cands_broad, target_dur=target_dur, duration_tol=args.duration_tol)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            print(f"[fetch-lrc] ERROR {ch_id or slug} ({title}): LRCLIB request failed ({exc})", file=sys.stderr)
            errors += 1
            continue

        if best is None:
            print(f"[fetch-lrc] MISS {ch_id or slug} ({title}): no matching synced LRC (dur={target_dur}, tol={args.duration_tol}s)")
            not_found += 1
            continue

        synced_txt = str(best.get("syncedLyrics") or "").strip()
        if _count_lrc_timestamp_lines(synced_txt) <= 0:
            print(f"[fetch-lrc] MISS {ch_id or slug} ({title}): candidate had no valid LRC timestamps")
            not_found += 1
            continue

        dst = ensure_within(lrc_dir / f"{slug}.lrc", proj_dir)
        atomic_write_text(dst, synced_txt + "\n")
        fetched += 1
        print(
            f"[fetch-lrc] OK {ch_id or slug} ({title}) -> {dst.name} "
            f"(dur={best.get('duration')}s, lines={_count_lrc_timestamp_lines(synced_txt)})"
        )

    print(
        f"[fetch-lrc] Done: fetched={fetched}, skipped={skipped}, not_found={not_found}, errors={errors} -> {lrc_dir}"
    )
    return 0


def cmd_prepare_song(args: argparse.Namespace) -> int:
    proj_dir = args.proj_dir.resolve()
    raw_ch = args.chapter.strip()
    ch_id = validate_safe_slug(normalize_chapter_id(raw_ch) or raw_ch, label="chapter")
    ch_num = chapter_num_from_id(ch_id) or 0

    title = args.title.strip()
    if not title:
        print("[prepare-song] ERROR: --title must be non-empty.", file=sys.stderr)
        return 1

    raw_slug = (args.slug or slugify_title(title)).strip().lower()
    slug = validate_safe_slug(raw_slug, label="slug")

    ja_path = args.lyrics_ja.resolve()
    if not ja_path.is_file():
        print(f"[prepare-song] ERROR: --lyrics-ja not found: {ja_path}", file=sys.stderr)
        return 1
    ja_lines = [ln.strip() for ln in ja_path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    if not ja_lines:
        print(f"[prepare-song] ERROR: --lyrics-ja contains 0 non-empty lines: {ja_path}", file=sys.stderr)
        return 1

    zh_lines: list[str] | None = None
    if args.lyrics_zh is not None:
        zh_path = args.lyrics_zh.resolve()
        if not zh_path.is_file():
            print(f"[prepare-song] ERROR: --lyrics-zh not found: {zh_path}", file=sys.stderr)
            return 1
        zh_lines = [ln.strip() for ln in zh_path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
        if len(zh_lines) != len(ja_lines):
            print(
                f"[prepare-song] ERROR: 1:1 line count mismatch for {ch_id} ({title}): "
                f"JA has {len(ja_lines)} line(s) vs ZH has {len(zh_lines)} line(s) "
                f"(delta={len(zh_lines) - len(ja_lines):+d}).",
                file=sys.stderr,
            )
            print(f"  JA first/last: {ja_lines[0]!r}  ...  {ja_lines[-1]!r}", file=sys.stderr)
            if zh_lines:
                print(f"  ZH first/last: {zh_lines[0]!r}  ...  {zh_lines[-1]!r}", file=sys.stderr)
            return 1

    # Upgraded OpenCC t2s + kana Simplified Chinese check on ZH lines
    if zh_lines is not None:
        cc = None
        opencc_err = None
        try:
            import opencc  # type: ignore[import-not-found]

            cc = opencc.OpenCC("t2s")
        except Exception as exc:
            opencc_err = str(exc)

        zh_violations: list[str] = []
        for idx, ztxt in enumerate(zh_lines):
            probs = _check_zh_string(ztxt, cc)
            if probs:
                zh_violations.append(f"idx={idx}: {ztxt!r} ({'; '.join(probs)})")

        if opencc_err:
            msg = f"[prepare-song] OpenCC unavailable ({opencc_err}); kana check still ran."
            if args.strict:
                print(f"ERROR {msg}", file=sys.stderr)
                return 1
            print(f"WARN {msg}", file=sys.stderr)

        if zh_violations:
            level = "ERROR" if args.strict else "WARN"
            print(
                f"[prepare-song] {level}: {len(zh_violations)} Simplified-ZH violation(s) in {ch_id}:",
                file=sys.stderr,
            )
            for v in zh_violations[:10]:
                print(f"  - {v}", file=sys.stderr)
            if args.strict:
                return 1

    trans_dir = (
        ensure_within(proj_dir / "translations" / "songs", proj_dir)
        if args.dual_day_songs
        else ensure_within(proj_dir / "translations", proj_dir)
    )
    bi_path = ensure_within(trans_dir / f"{ch_id}_bilingual.json", proj_dir)
    align_ja_path = ensure_within(proj_dir / "align_ja" / f"{ch_id}.txt", proj_dir)

    if bi_path.exists() and not args.force:
        print(
            f"[prepare-song] REFUSED: {bi_path} already exists (pass --force to overwrite).",
            file=sys.stderr,
        )
        return 1

    lines_out: list[dict[str, Any]] = []
    align_ja_lines: list[str] = []
    for idx, raw_ja in enumerate(ja_lines):
        zh_val = zh_lines[idx] if zh_lines is not None else ""
        m_sfx = _SFX_PREFIX_RE.match(raw_ja)
        if m_sfx:
            rec: dict[str, Any] = {"idx": idx, "ja": m_sfx.group(1).strip(), "zh": zh_val, "type": "sfx"}
        else:
            rec = {"idx": idx, "ja": raw_ja, "zh": zh_val}
            align_ja_lines.append(raw_ja)
        lines_out.append(rec)

    payload: dict[str, Any] = {
        "chapter": ch_id,
        "chapter_num": ch_num,
        "slug": slug,
        "title_ja": title,
        "title_zh": "",
    }
    if args.band:
        payload["band"] = validate_safe_slug(args.band.strip().lower(), label="band")
    if args.reading:
        payload["reading"] = args.reading.strip()
    if args.setlist_no:
        payload["setlist_no"] = args.setlist_no.strip()
    payload["line_count"] = len(lines_out)
    payload["sfx_events"] = []
    payload["lines"] = lines_out

    atomic_write_json(bi_path, payload)
    atomic_write_text(align_ja_path, "\n".join(align_ja_lines) + ("\n" if align_ja_lines else ""))

    print(
        f"[prepare-song] Wrote {bi_path} ({len(lines_out)} lines, idx=0..{len(lines_out) - 1}) "
        f"& {align_ja_path} ({len(align_ja_lines)} align lines)"
    )
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Manage permanent song/LRC/glossary library and run health diagnostics.")
    p.add_argument("--lib-root", type=Path, default=DEFAULT_LIB_ROOT)
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("archive", help="Archive verified studio-clean songs & glossary from a concert project.")
    pa.add_argument("--proj-dir", type=Path, required=True)
    pa.add_argument("--band", type=str, required=True)
    pa.add_argument("--force", action="store_true", help="Overwrite existing longer/verified lines and allow duplicate slugs.")
    pa.set_defaults(func=cmd_archive)

    pl = sub.add_parser("lookup", help="List or search songs in the library.")
    pl.add_argument("--band", type=str, default=None)
    pl.add_argument("--title", type=str, default=None)
    pl.add_argument("--slug", type=str, default=None)
    pl.add_argument("--list", action="store_true")
    pl.set_defaults(func=cmd_lookup)

    pe = sub.add_parser("export", help="Export a library song directly into a new concert project.")
    pe.add_argument("--band", type=str, required=True)
    pe.add_argument("--slug", type=str, required=True)
    pe.add_argument("--chapter", type=str, required=True)
    pe.add_argument("--proj-dir", type=Path, required=True)
    pe.set_defaults(func=cmd_export)

    pr = sub.add_parser("rebuild-index", help="Rebuild library/index.json from songs/, lrc/, glossaries/, and themes/.")
    pr.set_defaults(func=cmd_rebuild_index)

    pd = sub.add_parser("doctor", help="Audit Python venvs, Windows fonts, index sync, ZH text gates & __pycache__.")
    pd.add_argument("--strict", action="store_true", help="Treat warnings as failures (exit 1).")
    pd.set_defaults(func=cmd_doctor)

    pf = sub.add_parser("fetch-lrc", help="Fetch synced studio .lrc files from LRCLIB into <proj>/research/lrc/.")
    pf.add_argument("--proj-dir", type=Path, required=True)
    pf.add_argument("--setlist", type=Path, default=None, help="Optional explicit setlist.json path.")
    pf.add_argument("--artist", type=str, default=None, help="Optional artist name override for LRCLIB search.")
    pf.add_argument("--band", type=str, default=None, help="Optional band key/alias for artist lookup.")
    pf.add_argument("--chapters", type=str, default=None, help="Optional comma-separated chapter IDs filter.")
    pf.add_argument("--duration-tol", type=float, default=15.0, help="Max duration tolerance in seconds (default: 15.0).")
    pf.add_argument("--timeout", type=float, default=10.0, help="HTTP request timeout in seconds (default: 10.0).")
    pf.add_argument("--force", action="store_true", help="Re-fetch even if an .lrc already exists.")
    pf.set_defaults(func=cmd_fetch_lrc)

    pp = sub.add_parser("prepare-song", help="Validate 1:1 JA/ZH lyrics & generate chXX_bilingual.json + align_ja/<chXX>.txt.")
    pp.add_argument("--proj-dir", type=Path, required=True)
    pp.add_argument("--chapter", type=str, required=True, help="Chapter ID (e.g. ch02).")
    pp.add_argument("--title", type=str, required=True, help="Official song title.")
    pp.add_argument("--lyrics-ja", type=Path, required=True, help="Plain-text Japanese lyrics file (1 line per cue).")
    pp.add_argument("--lyrics-zh", type=Path, default=None, help="Optional plain-text Simplified Chinese translation file (strict 1:1).")
    pp.add_argument("--slug", type=str, default=None, help="Optional song slug (auto-slugified from title if omitted).")
    pp.add_argument("--band", type=str, default=None, help="Optional band identifier.")
    pp.add_argument("--reading", type=str, default=None, help="Optional Japanese reading/furigana of song title.")
    pp.add_argument("--setlist-no", type=str, default=None, help="Optional setlist track number (e.g. '01', 'EN1').")
    pp.add_argument("--dual-day-songs", action="store_true", help="Write chXX_bilingual.json under translations/songs/.")
    pp.add_argument("--strict", action="store_true", help="Fail non-zero on any OpenCC/kana Simplified Chinese violation.")
    pp.add_argument("--force", action="store_true", help="Overwrite existing chXX_bilingual.json.")
    pp.set_defaults(func=cmd_prepare_song)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
