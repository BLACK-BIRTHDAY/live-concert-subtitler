#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Deterministic builder and schema validator for `<proj>/audio/manifest.json`.

Synthesizes canonical `manifest.json` (schema_version=1) by merging:
  1. `probe.json` (`<proj>/audio/probe.json` or `<proj>/probe.json`)
  2. Optional `chapter_audio_structure.json` (`<proj>/audio/chapter_audio_structure.json`)
  3. Optional `setlist.json` (`<proj>/research/setlist.json` or `<proj>/../research/setlist.json`)

Auto-populates `mc_segments` for chapters typed `mc` / `narration` / `relay` /
`curtain_call` (plus any explicit `mc_segments` overrides in `setlist.json`),
validates the resulting schema, and writes atomically via `lcs_common`.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from lcs_common import (  # noqa: E402
    atomic_write_json,
    chapter_num_from_id,
    find_first_existing,
    find_manifest_path,
    is_song_chapter,
    normalize_chapter_id,
    read_json,
    setup_d_drive_env,
)

SCHEMA_VERSION = 1

MC_CHAPTER_TYPES = frozenset({"mc", "narration", "relay", "curtain_call"})
NON_VAD_MC_TYPES = frozenset({"narration", "relay", "curtain_call", "spoken"})
FORBIDDEN_SONG_TYPES = frozenset({"opening_se", "solo", "curtain_call", "encore_wait"})
KNOWN_CHAPTER_TYPES = frozenset(
    {
        "song",
        "song_plus_solo",
        "song_plus_mc",
        "song_plus_curtain_call",
        "song_plus_encore_wait",
        "encore_song",
        "mc",
        "narration",
        "relay",
        "curtain_call",
        "opening_se",
        "solo",
        "interlude",
        "encore_wait",
        "non_song",
    }
)


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _as_float(val: Any, default: float | None = None) -> float | None:
    if val is None or isinstance(val, bool) or val == "":
        return default
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _as_optional_bool(val: Any) -> bool | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    return None


def _classify_acoustic_hint(
    ch_num: int,
    total_chapters: int,
    dur_sec: float,
    struct_item: dict[str, Any] | None,
) -> tuple[str, dict[str, Any] | None]:
    """Derive a conservative default chapter type from 1s acoustic structure metrics."""
    if not isinstance(struct_item, dict):
        if ch_num == 1 and dur_sec < 180.0:
            return "opening_se", None
        return "song", None

    loud_secs = float(_as_float(struct_item.get("loud_secs"), 0.0) or 0.0)
    quiet_secs = float(_as_float(struct_item.get("quiet_or_silent_secs"), 0.0) or 0.0)
    mean_db = _as_float(struct_item.get("overall_mean_db"), -30.0)
    p90_db = _as_float(struct_item.get("p90_db"), -20.0)
    denom = max(dur_sec, 1.0)
    loud_ratio = loud_secs / denom
    quiet_ratio = quiet_secs / denom

    if ch_num == 1 and dur_sec < 210.0 and loud_ratio < 0.35:
        hint = "opening_se"
    elif ch_num == total_chapters and dur_sec < 240.0 and loud_ratio < 0.25:
        hint = "curtain_call"
    elif loud_ratio >= 0.45 and dur_sec >= 90.0:
        hint = "song"
    elif loud_ratio < 0.25 and quiet_ratio >= 0.35:
        hint = "mc"
    elif dur_sec < 60.0 and loud_ratio < 0.35:
        hint = "interlude"
    elif (mean_db is not None and mean_db >= -18.0) and dur_sec >= 90.0:
        hint = "song"
    else:
        hint = "mc"

    meta = {
        "hint_type": hint,
        "loud_ratio": round(loud_ratio, 3),
        "quiet_ratio": round(quiet_ratio, 3),
        "overall_mean_db": round(float(mean_db), 1) if mean_db is not None else None,
        "p90_db": round(float(p90_db), 1) if p90_db is not None else None,
    }
    return hint, meta


def _index_structure(struct_data: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Index `chapter_audio_structure.json` entries by canonical chapter_id."""
    if not isinstance(struct_data, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    items = struct_data.get("structure")
    if isinstance(items, list):
        for idx, item in enumerate(items, 1):
            if not isinstance(item, dict):
                continue
            raw_id = item.get("chapter_id") or item.get("id") or item.get("chapter") or idx
            cid = normalize_chapter_id(raw_id)
            if cid:
                out[cid] = item
    return out


def _parse_setlist(
    setlist_data: Any,
    total_probe_chapters: int,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Parse flexible `setlist.json` layouts into (top_meta, by_chapter_id, explicit_mc_segments)."""
    if setlist_data is None:
        return {}, {}, []

    top_meta: dict[str, Any] = {}
    raw_entries: list[Any] = []
    explicit_mcs: list[dict[str, Any]] = []

    if isinstance(setlist_data, list):
        raw_entries = setlist_data
    elif isinstance(setlist_data, dict):
        top_meta = setlist_data
        for key in ("chapters", "tracks", "setlist", "items"):
            val = setlist_data.get(key)
            if isinstance(val, list):
                raw_entries = val
                break
        mcs = setlist_data.get("mc_segments")
        if isinstance(mcs, list):
            explicit_mcs = [m for m in mcs if isinstance(m, dict)]
    else:
        raise ValueError(f"Expected dict or list in setlist.json, got {type(setlist_data).__name__}")

    by_cid: dict[str, dict[str, Any]] = {}
    positional_fallback = (
        len(raw_entries) == total_probe_chapters
        and all(
            isinstance(x, dict)
            and not any(x.get(k) is not None for k in ("chapter_id", "id", "chapter"))
            for x in raw_entries
        )
    )
    for pos, item in enumerate(raw_entries, 1):
        if not isinstance(item, dict):
            continue
        raw_cid = item.get("chapter_id") or item.get("id") or item.get("chapter")
        if raw_cid is None and positional_fallback:
            raw_cid = pos
        cid = normalize_chapter_id(raw_cid)
        if cid:
            by_cid[cid] = item
    return top_meta, by_cid, explicit_mcs


def build_manifest(
    proj_dir: Path,
    probe_data: dict[str, Any],
    *,
    structure_data: dict[str, Any] | None = None,
    setlist_data: Any = None,
    band: str | None = None,
    concert_title: str | None = None,
) -> dict[str, Any]:
    """Synthesize a canonical schema_version=1 manifest dict."""
    if not isinstance(probe_data, dict):
        raise ValueError("probe.json must be a JSON object")

    raw_chapters = probe_data.get("chapters")
    if not isinstance(raw_chapters, list) or not raw_chapters:
        raise ValueError("probe.json contains no chapters")

    fmt = probe_data.get("format") if isinstance(probe_data.get("format"), dict) else {}
    struct_by_cid = _index_structure(structure_data)
    setlist_meta, setlist_by_cid, explicit_mcs = _parse_setlist(setlist_data, len(raw_chapters))

    resolved_band = str(
        band
        if band is not None
        else (setlist_meta.get("band") or "")
    ).strip()
    resolved_title = str(
        concert_title
        if concert_title is not None
        else (
            setlist_meta.get("concert_title")
            or setlist_meta.get("concert")
            or setlist_meta.get("title")
            or proj_dir.resolve().name
        )
    ).strip()
    source_mkv = str(
        (structure_data.get("mkv") if isinstance(structure_data, dict) else None)
        or setlist_meta.get("source_mkv")
        or setlist_meta.get("mkv_path")
        or fmt.get("filename")
        or ""
    ).strip()

    chapters: list[dict[str, Any]] = []
    ch_map: dict[str, dict[str, Any]] = {}
    total_ch = len(raw_chapters)

    for idx, pch in enumerate(raw_chapters, 1):
        if not isinstance(pch, dict):
            raise ValueError(f"probe.json chapter #{idx} is not a JSON object")
        cid = normalize_chapter_id(idx)
        start_val = _as_float(pch.get("start_time"))
        end_val = _as_float(pch.get("end_time"))
        if start_val is None or end_val is None:
            raise ValueError(f"probe.json chapter {cid} missing numeric start_time/end_time")

        start_sec = round(start_val, 3)
        end_sec = round(end_val, 3)
        dur_sec = round(end_sec - start_sec, 3)

        st_item = struct_by_cid.get(cid)
        sl_item = setlist_by_cid.get(cid) or {}
        tags = pch.get("tags") if isinstance(pch.get("tags"), dict) else {}

        hint_type, acoustic_hint = _classify_acoustic_hint(idx, total_ch, dur_sec, st_item)

        raw_type = sl_item.get("type")
        ctype = str(raw_type).strip().lower() if raw_type else hint_type

        explicit_is_song = _as_optional_bool(sl_item.get("is_song"))
        if explicit_is_song is not None:
            song_flag = explicit_is_song
        else:
            song_flag = is_song_chapter({"type": ctype})

        title = str(
            sl_item.get("title")
            or sl_item.get("title_ja")
            or sl_item.get("name")
            or tags.get("title")
            or f"Chapter {idx:02d}"
        ).strip()
        slug = str(sl_item.get("slug") or "").strip()

        tail_trim_raw = sl_item.get("tail_trim_sec")
        tail_trim_sec = round(float(tail_trim_raw), 3) if _is_finite_number(tail_trim_raw) else None
        if tail_trim_raw is not None and not _is_finite_number(tail_trim_raw):
            # Preserve invalid value so validator catches it deterministically.
            tail_trim_sec = tail_trim_raw  # type: ignore[assignment]

        noisy_opt = _as_optional_bool(sl_item.get("noisy"))
        noisy = bool(noisy_opt) if noisy_opt is not None else False

        use_vad_opt = _as_optional_bool(sl_item.get("use_vad"))
        lrc_file = sl_item.get("lrc_file")
        if lrc_file is not None:
            lrc_file = str(lrc_file).strip() or None

        ch_num_val = chapter_num_from_id(cid)
        ch_entry: dict[str, Any] = {
            "chapter": ch_num_val if ch_num_val is not None else idx,
            "chapter_id": cid,
            "id": cid,
            "title": title,
            "slug": slug,
            "type": ctype,
            "is_song": song_flag,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "duration_sec": dur_sec,
            "tail_trim_sec": tail_trim_sec,
            "noisy": noisy,
            "wav_16k_path": str(sl_item.get("wav_16k_path") or f"audio/chapters_16k/{cid}.wav"),
            "flac_path": str(sl_item.get("flac_path") or f"audio/chapters_flac/{cid}.flac"),
        }
        if use_vad_opt is not None:
            ch_entry["use_vad"] = use_vad_opt
        if lrc_file is not None:
            ch_entry["lrc_file"] = lrc_file
        for opt_key in (
            "setlist_no",
            "title_ja",
            "title_zh",
            "title_en",
            "reading",
            "subtype",
            "studio_sec",
            "studio_duration_sec",
            "lyricist",
            "composer",
            "arranger",
            "lyrics",
            "music",
            "arrangement",
            "notes",
        ):
            if sl_item.get(opt_key) not in (None, ""):
                ch_entry[opt_key] = sl_item[opt_key]
        if acoustic_hint is not None:
            ch_entry["acoustic_hint"] = acoustic_hint

        chapters.append(ch_entry)
        ch_map[cid] = ch_entry

    master_dur = _as_float(fmt.get("duration"))
    if master_dur is None or master_dur <= 0.0:
        master_dur = max(float(c["end_sec"]) for c in chapters)
    master_duration_sec = round(float(master_dur), 3)

    # Synthesize mc_segments: merge explicit setlist overrides + auto-populate MC chapter types.
    mc_segments: list[dict[str, Any]] = []
    covered_cids: set[str] = set()
    seen_mc_ids: set[str] = set()

    for ov in explicit_mcs:
        raw_cid = ov.get("chapter_id") or ov.get("chapter") or ov.get("mc_id") or ov.get("id")
        cid = normalize_chapter_id(raw_cid) if raw_cid is not None else ""
        ch = ch_map.get(cid, {})
        raw_mid = str(ov.get("mc_id") or ov.get("id") or cid).strip()
        mid = raw_mid or cid
        if not mid:
            continue

        mtype = str(ov.get("type") or ov.get("track_type") or ch.get("type") or "mc").strip().lower()
        abs_s = _as_float(ov.get("abs_start_sec", ov.get("abs_start")))
        abs_e = _as_float(ov.get("abs_end_sec", ov.get("abs_end")))
        offset_in_ch = _as_float(ov.get("offset_in_chapter_sec"), 0.0) or 0.0
        if abs_s is None and ch:
            abs_s = round(float(ch["start_sec"]) + offset_in_ch, 3)
        if abs_e is None and ch:
            abs_e = float(ch["end_sec"])
        dur_m = _as_float(ov.get("duration_sec", ov.get("duration")))
        if dur_m is None and abs_s is not None and abs_e is not None:
            dur_m = round(abs_e - abs_s, 3)

        noisy_opt = _as_optional_bool(ov.get("noisy"))
        if noisy_opt is None and ch:
            noisy_val = bool(ch.get("noisy", False))
        else:
            noisy_val = bool(noisy_opt) if noisy_opt is not None else False

        use_vad_opt = _as_optional_bool(ov.get("use_vad"))
        if use_vad_opt is None and ch and "use_vad" in ch:
            use_vad_val = bool(ch["use_vad"])
        elif use_vad_opt is not None:
            use_vad_val = use_vad_opt
        else:
            use_vad_val = mtype not in NON_VAD_MC_TYPES

        default_wav = ch.get("wav_16k_path") if (ch and mid.lower() == cid.lower()) else f"audio/chapters_16k/{mid}.wav"
        mc_entry: dict[str, Any] = {
            "mc_id": mid,
            "chapter_id": cid or mid,
            "label": str(ov.get("label") or ov.get("title") or ch.get("title") or mid).strip(),
            "abs_start_sec": round(float(abs_s), 3) if abs_s is not None else 0.0,
            "abs_end_sec": round(float(abs_e), 3) if abs_e is not None else 0.0,
            "duration_sec": round(float(dur_m), 3) if dur_m is not None else 0.0,
            "offset_in_chapter_sec": round(offset_in_ch, 3),
            "type": mtype,
            "noisy": noisy_val,
            "use_vad": use_vad_val,
            "wav_16k_path": str(ov.get("wav_16k_path") or default_wav),
        }
        if ov.get("notes"):
            mc_entry["notes"] = str(ov["notes"])
        mc_segments.append(mc_entry)
        seen_mc_ids.add(mid.lower())
        if cid:
            covered_cids.add(cid)

    for ch in chapters:
        cid = ch["chapter_id"]
        ctype = ch["type"]
        if ctype not in MC_CHAPTER_TYPES:
            continue
        if cid in covered_cids or cid.lower() in seen_mc_ids:
            continue
        use_vad_val = bool(ch["use_vad"]) if "use_vad" in ch else (ctype not in NON_VAD_MC_TYPES)
        mc_entry = {
            "mc_id": cid,
            "chapter_id": cid,
            "label": ch["title"],
            "abs_start_sec": ch["start_sec"],
            "abs_end_sec": ch["end_sec"],
            "duration_sec": ch["duration_sec"],
            "offset_in_chapter_sec": 0.0,
            "type": ctype,
            "noisy": bool(ch.get("noisy", False)),
            "use_vad": use_vad_val,
            "wav_16k_path": ch["wav_16k_path"],
        }
        if ch.get("notes"):
            mc_entry["notes"] = ch["notes"]
        mc_segments.append(mc_entry)
        seen_mc_ids.add(cid.lower())

    mc_segments.sort(key=lambda m: (float(m["abs_start_sec"]), float(m["abs_end_sec"]), str(m["mc_id"])))

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "band": resolved_band,
        "concert_title": resolved_title,
        "concert": resolved_title,
        "master_duration_sec": master_duration_sec,
        "source_mkv": source_mkv,
        "chapters": chapters,
        "mc_segments": mc_segments,
    }
    return manifest


def validate_manifest(manifest: Any) -> tuple[list[str], list[str]]:
    """Validate manifest schema invariants. Returns `(errors, warnings)`."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(manifest, dict):
        return [f"Manifest root must be a JSON object, got {type(manifest).__name__}"], []

    sv = manifest.get("schema_version")
    if sv is None:
        warnings.append("Missing top-level 'schema_version' (canonical schema uses schema_version=1).")
    elif isinstance(sv, bool) or not isinstance(sv, int) or sv < 1:
        errors.append(f"Invalid 'schema_version': expected positive int, got {sv!r}")

    if not str(manifest.get("band") or "").strip():
        warnings.append("Top-level 'band' is empty.")
    if not str(manifest.get("concert_title") or manifest.get("concert") or "").strip():
        warnings.append("Top-level 'concert_title' is empty.")

    master_dur = manifest.get("master_duration_sec")
    if not _is_finite_number(master_dur) or float(master_dur) <= 0.0:
        errors.append(f"Missing or non-positive 'master_duration_sec': {master_dur!r}")
        master_dur_f: float | None = None
    else:
        master_dur_f = float(master_dur)

    chapters = manifest.get("chapters")
    if not isinstance(chapters, list) or not chapters:
        errors.append("Missing or empty 'chapters' list.")
        chapters = []

    mc_segments = manifest.get("mc_segments")
    if mc_segments is None:
        errors.append("Missing required top-level 'mc_segments' list (use [] for 0-MC concerts).")
        mc_segments = []
    elif not isinstance(mc_segments, list):
        errors.append(f"'mc_segments' must be a list, got {type(mc_segments).__name__}")
        mc_segments = []

    seen_cids: set[str] = set()
    valid_cids: set[str] = set()
    prev_end: float | None = None
    prev_cid: str | None = None

    for idx, ch in enumerate(chapters, 1):
        loc = f"chapters[{idx - 1}]"
        if not isinstance(ch, dict):
            errors.append(f"{loc}: entry must be an object, got {type(ch).__name__}")
            continue

        raw_cid = ch.get("chapter_id") or ch.get("id")
        if not isinstance(raw_cid, str) or not raw_cid.strip():
            errors.append(f"{loc}: missing non-empty 'chapter_id'")
            cid = f"#{idx}"
        else:
            cid = normalize_chapter_id(raw_cid)
            loc = f"chapter {cid}"
            if cid in seen_cids:
                errors.append(f"{loc}: duplicate chapter_id '{raw_cid}' (normalized '{cid}')")
            seen_cids.add(cid)
            valid_cids.add(cid)
            valid_cids.add(raw_cid.strip())

        s = ch.get("start_sec")
        e = ch.get("end_sec")
        d = ch.get("duration_sec")
        if not _is_finite_number(s) or float(s) < 0.0:
            errors.append(f"{loc}: invalid 'start_sec' ({s!r}); must be >= 0")
        if not _is_finite_number(e) or float(e) <= 0.0:
            errors.append(f"{loc}: invalid 'end_sec' ({e!r}); must be > 0")
        if not _is_finite_number(d) or float(d) <= 0.0:
            errors.append(f"{loc}: invalid 'duration_sec' ({d!r}); must be > 0")

        if _is_finite_number(s) and _is_finite_number(e):
            sf, ef = float(s), float(e)
            if ef <= sf:
                errors.append(f"{loc}: end_sec ({ef}) must be > start_sec ({sf})")
            if _is_finite_number(d):
                df = float(d)
                if abs(df - (ef - sf)) > 0.15:
                    errors.append(
                        f"{loc}: duration_sec ({df}) disagrees with end_sec - start_sec ({ef - sf:.3f})"
                    )
            if prev_end is not None and sf < prev_end - 0.01:
                errors.append(
                    f"{loc}: non-monotonic start_sec ({sf}) overlaps previous {prev_cid} end_sec ({prev_end})"
                )
            if master_dur_f is not None and ef > master_dur_f + 1.0:
                errors.append(
                    f"{loc}: end_sec ({ef}) exceeds master_duration_sec ({master_dur_f})"
                )
            elif master_dur_f is not None and ef > master_dur_f + 0.05:
                warnings.append(
                    f"{loc}: end_sec ({ef}) slightly exceeds master_duration_sec ({master_dur_f})"
                )
            prev_end = ef
            prev_cid = cid

        ctype = str(ch.get("type") or "").strip().lower()
        if not ctype:
            errors.append(f"{loc}: missing non-empty 'type'")
        elif ctype not in KNOWN_CHAPTER_TYPES:
            warnings.append(f"{loc}: unrecognized chapter type '{ctype}'")

        if "is_song" in ch and ch["is_song"] is not None:
            if not isinstance(ch["is_song"], bool):
                errors.append(f"{loc}: 'is_song' must be boolean, got {ch['is_song']!r}")
            elif ch["is_song"] and ctype in FORBIDDEN_SONG_TYPES:
                warnings.append(f"{loc}: is_song=true on forbidden-zone type '{ctype}'")

        tt = ch.get("tail_trim_sec")
        if tt is not None:
            if not _is_finite_number(tt) or float(tt) <= 0.0:
                errors.append(f"{loc}: invalid 'tail_trim_sec' ({tt!r}); must be > 0 or null")
            elif _is_finite_number(d) and float(tt) > float(d) + 0.05:
                errors.append(
                    f"{loc}: tail_trim_sec ({float(tt)}) exceeds chapter duration_sec ({float(d)})"
                )

        for bkey in ("noisy", "use_vad"):
            if bkey in ch and ch[bkey] is not None and not isinstance(ch[bkey], bool):
                errors.append(f"{loc}: '{bkey}' must be boolean, got {ch[bkey]!r}")

    seen_mids: set[str] = set()
    for idx, mc in enumerate(mc_segments):
        loc = f"mc_segments[{idx}]"
        if not isinstance(mc, dict):
            errors.append(f"{loc}: entry must be an object, got {type(mc).__name__}")
            continue

        mid = str(mc.get("mc_id") or "").strip()
        if not mid:
            errors.append(f"{loc}: missing non-empty 'mc_id'")
        else:
            loc = f"mc_segment {mid}"
            if mid.lower() in seen_mids:
                errors.append(f"{loc}: duplicate mc_id '{mid}'")
            seen_mids.add(mid.lower())

        mc_cid = str(mc.get("chapter_id") or "").strip()
        if not mc_cid:
            errors.append(f"{loc}: missing non-empty 'chapter_id'")
        elif valid_cids:
            norm_mc_cid = normalize_chapter_id(mc_cid)
            if mc_cid not in valid_cids and norm_mc_cid not in valid_cids:
                errors.append(f"{loc}: chapter_id '{mc_cid}' not found in chapters[]")

        ms = mc.get("abs_start_sec")
        me = mc.get("abs_end_sec")
        md = mc.get("duration_sec")
        if not _is_finite_number(ms) or float(ms) < 0.0:
            errors.append(f"{loc}: invalid 'abs_start_sec' ({ms!r}); must be >= 0")
        if not _is_finite_number(me) or float(me) <= 0.0:
            errors.append(f"{loc}: invalid 'abs_end_sec' ({me!r}); must be > 0")
        if not _is_finite_number(md) or float(md) <= 0.0:
            errors.append(f"{loc}: invalid 'duration_sec' ({md!r}); must be > 0")
        if _is_finite_number(ms) and _is_finite_number(me):
            msf, mef = float(ms), float(me)
            if mef <= msf:
                errors.append(f"{loc}: abs_end_sec ({mef}) must be > abs_start_sec ({msf})")
            if _is_finite_number(md) and abs(float(md) - (mef - msf)) > 0.15:
                errors.append(
                    f"{loc}: duration_sec ({float(md)}) disagrees with abs_end_sec - abs_start_sec ({mef - msf:.3f})"
                )
            if master_dur_f is not None and mef > master_dur_f + 1.0:
                errors.append(
                    f"{loc}: abs_end_sec ({mef}) exceeds master_duration_sec ({master_dur_f})"
                )

        for bkey in ("noisy", "use_vad"):
            if bkey in mc and mc[bkey] is not None and not isinstance(mc[bkey], bool):
                errors.append(f"{loc}: '{bkey}' must be boolean, got {mc[bkey]!r}")

        if "wav_16k_path" in mc and (not isinstance(mc["wav_16k_path"], str) or not mc["wav_16k_path"].strip()):
            errors.append(f"{loc}: 'wav_16k_path' must be a non-empty string")

    return errors, warnings


def _print_validation(path_label: str, manifest: dict[str, Any], errors: list[str], warnings: list[str]) -> None:
    chs = manifest.get("chapters") if isinstance(manifest, dict) else []
    mcs = manifest.get("mc_segments") if isinstance(manifest, dict) else []
    n_songs = sum(1 for c in (chs or []) if isinstance(c, dict) and is_song_chapter(c))
    n_ch = len(chs) if isinstance(chs, list) else 0
    n_mc = len(mcs) if isinstance(mcs, list) else 0
    dur = manifest.get("master_duration_sec") if isinstance(manifest, dict) else None
    status = "VALID" if not errors else f"INVALID ({len(errors)} error(s))"
    print(
        f"[init-manifest] {status} | {path_label} | chapters={n_ch} (songs={n_songs}), "
        f"mc_segments={n_mc}, master_duration_sec={dur}",
        flush=True,
    )
    for w in warnings:
        print(f"  [WARN] {w}", flush=True)
    for e in errors:
        print(f"  [ERR]  {e}", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Deterministically build and schema-validate <proj>/audio/manifest.json."
    )
    ap.add_argument("--proj-dir", type=Path, required=True, help="Concert project directory on D: drive.")
    ap.add_argument(
        "--probe-json",
        type=Path,
        default=None,
        help="Path to ffprobe JSON (auto-finds <proj>/audio/probe.json then <proj>/probe.json).",
    )
    ap.add_argument(
        "--structure-json",
        type=Path,
        default=None,
        help="Path to chapter_audio_structure.json (auto-finds <proj>/audio/chapter_audio_structure.json).",
    )
    ap.add_argument(
        "--setlist-json",
        type=Path,
        default=None,
        help="Path to setlist.json (auto-finds <proj>/research/setlist.json then <proj>/../research/setlist.json).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output manifest path (default: <proj>/audio/manifest.json).",
    )
    ap.add_argument("--band", type=str, default=None, help="Band identifier (e.g. mygo, ave_mujica, roselia).")
    ap.add_argument("--concert-title", type=str, default=None, help="Concert display title.")
    ap.add_argument("--dry-run", action="store_true", help="Build and validate without writing --out.")
    ap.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate an existing manifest.json and exit non-zero on schema errors.",
    )
    ap.add_argument("--force", action="store_true", help="Overwrite existing manifest.json at --out.")
    args = ap.parse_args(argv)

    proj = args.proj_dir.resolve()
    setup_d_drive_env(proj)

    if args.validate_only:
        target = args.out.resolve() if args.out is not None else find_manifest_path(proj)
        if not target.exists():
            print(f"[init-manifest] ERROR: Manifest not found: {target}", file=sys.stderr, flush=True)
            return 1
        try:
            data = read_json(target)
        except Exception as exc:
            print(f"[init-manifest] ERROR: Failed to parse {target}: {exc}", file=sys.stderr, flush=True)
            return 1
        errors, warnings = validate_manifest(data)
        _print_validation(str(target), data, errors, warnings)
        return 0 if not errors else 1

    out_path = (args.out or (proj / "audio" / "manifest.json")).resolve()
    if out_path.exists() and not args.force and not args.dry_run:
        print(
            f"[init-manifest] REFUSED: {out_path} already exists. Pass --force to overwrite or --validate-only to check it.",
            file=sys.stderr,
            flush=True,
        )
        return 1

    probe_path = (
        args.probe_json.resolve()
        if args.probe_json is not None
        else find_first_existing([proj / "audio" / "probe.json", proj / "probe.json"])
    )
    if probe_path is None or not probe_path.exists():
        print(
            f"[init-manifest] ERROR: probe.json not found (checked {args.probe_json or proj / 'audio' / 'probe.json'} and {proj / 'probe.json'}).",
            file=sys.stderr,
            flush=True,
        )
        return 1

    struct_path = (
        args.structure_json.resolve()
        if args.structure_json is not None
        else find_first_existing([proj / "audio" / "chapter_audio_structure.json"])
    )
    if args.structure_json is not None and not struct_path.exists():
        print(f"[init-manifest] ERROR: --structure-json not found: {struct_path}", file=sys.stderr, flush=True)
        return 1

    setlist_path = (
        args.setlist_json.resolve()
        if args.setlist_json is not None
        else find_first_existing([proj / "research" / "setlist.json", proj.parent / "research" / "setlist.json"])
    )
    if args.setlist_json is not None and not setlist_path.exists():
        print(f"[init-manifest] ERROR: --setlist-json not found: {setlist_path}", file=sys.stderr, flush=True)
        return 1

    probe_data = read_json(probe_path)
    struct_data = read_json(struct_path) if struct_path is not None else None
    setlist_data = read_json(setlist_path) if setlist_path is not None else None

    print(
        f"[init-manifest] Inputs: probe={probe_path.name}"
        f" | structure={struct_path.name if struct_path else 'none'}"
        f" | setlist={setlist_path.name if setlist_path else 'none'}",
        flush=True,
    )

    manifest = build_manifest(
        proj,
        probe_data,
        structure_data=struct_data,
        setlist_data=setlist_data,
        band=args.band,
        concert_title=args.concert_title,
    )
    errors, warnings = validate_manifest(manifest)
    _print_validation(str(out_path) + (" [dry-run]" if args.dry_run else ""), manifest, errors, warnings)
    if errors:
        return 1

    if args.dry_run:
        return 0

    atomic_write_json(out_path, manifest)
    print(f"[init-manifest] Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
