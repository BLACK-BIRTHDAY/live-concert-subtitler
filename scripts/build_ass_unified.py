#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Unified Multi-Band Production ASS Builder (Zero Band-Name Hardcoding, Extensible Vector Plugins).

Single data-driven engine reading `library/themes/<band>.json` + extensible decoration plugin
registries (`DIVIDER_PLUGINS`, `SPEAKER_BADGE_PLUGINS`, `TITLE_CARD_PLUGINS`):
  - Built-in plugins:
      * Ave Mujica:         baroque_opera + gothic_filigree + opera_crest
      * RAISE A SUILEN:     cyber_hud + soundwave_eq + cyber_pill/mini_eq
      * MyGO!!!!!:          seam_poetry + seam_stitch + member_stitch
      * Roselia:            rose_opera + rose_thorn + rose_crest
      * Togenashi Togeari:  punk_thorn + thorn_slash + punk_tape
      * Declarative:        custom_vector (divider + speaker_badge + title_card from `theme["vector_specs"]`)
  - External drop-in plugins:
      * Auto-loads `*.py` from `library/themes/plugins/` and optional `theme["plugins"]["custom_module"]`.

Enforces every SKILL.md §5.1–§5.4 & Rules #5–#12 hard gate via `ass_core.audit_ass_hard_gates`
before atomically committing `--out-ass`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable

from ass_core import (
    HARD_MIN_DURATION_CS,
    MIN_DURATION_CS,
    SFX_GAP_PAD_CS,
    SFX_IDEAL_CS,
    SFX_MAX_CS,
    SFX_MIN_CS,
    AssEvent,
    FontRegistry,
    TimedCue,
    audit_ass_hard_gates,
    cs_to_ass_time,
    emit_layered_text,
    escape_ass_text,
    est_text_px,
    has_cjk,
    load_theme,
    normalize_p_zero,
    resolve_member,
    sanitize_ass_field,
    sec_to_cs,
    write_ass_bom_crlf,
)
from lcs_common import (
    LIB_ROOT,
    atomic_write_json,
    find_first_existing,
    is_song_chapter,
    load_manifest,
    normalize_chapter_id,
    read_json,
    resolve_dual_day_candidates,
    setup_d_drive_env,
)

DEFAULT_FALLBACK_DURATION_SEC = 7200.0
_ZH_SPLIT_PUNCT = set(" ，,、。！？!?;；/・…—")

# ---------------------------------------------------------------------------
# Extensible Decoration Plugin Registries & External Drop-In Auto-Loader
# ---------------------------------------------------------------------------
DividerPlugin = Callable[..., None]
SpeakerBadgePlugin = Callable[..., tuple[str, str]]
TitleCardPlugin = Callable[..., tuple[list[AssEvent], list[dict[str, Any]]]]

DIVIDER_PLUGINS: dict[str, DividerPlugin] = {}
SPEAKER_BADGE_PLUGINS: dict[str, SpeakerBadgePlugin] = {}
TITLE_CARD_PLUGINS: dict[str, TitleCardPlugin] = {}
_LOADED_PLUGIN_FILES: set[str] = set()


def register_divider(name: str) -> Callable[[DividerPlugin], DividerPlugin]:
    def _dec(fn: DividerPlugin) -> DividerPlugin:
        DIVIDER_PLUGINS[name] = fn
        return fn
    return _dec


def register_speaker_badge(name: str) -> Callable[[SpeakerBadgePlugin], SpeakerBadgePlugin]:
    def _dec(fn: SpeakerBadgePlugin) -> SpeakerBadgePlugin:
        SPEAKER_BADGE_PLUGINS[name] = fn
        return fn
    return _dec


def register_title_card(name: str) -> Callable[[TitleCardPlugin], TitleCardPlugin]:
    def _dec(fn: TitleCardPlugin) -> TitleCardPlugin:
        TITLE_CARD_PLUGINS[name] = fn
        return fn
    return _dec


def _load_plugin_file(py_path: Path) -> bool:
    key = os.path.normcase(str(py_path.resolve()))
    if key in _LOADED_PLUGIN_FILES:
        return False
    # Ensure plugins executing `from build_ass_unified import register_*` bind to the live module
    sys.modules.setdefault("build_ass_unified", sys.modules[__name__])
    mod_name = f"_lcs_ext_plugin_{py_path.stem}_{abs(hash(key)) & 0xFFFF:x}"
    spec = importlib.util.spec_from_file_location(mod_name, str(py_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load external ASS plugin module: {py_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    _LOADED_PLUGIN_FILES.add(key)
    return True


def load_external_plugins(theme: dict[str, Any], theme_path: Path | None = None) -> list[str]:
    """Auto-import drop-in plugin modules from ``library/themes/plugins/*.py`` and ``theme.plugins.custom_module``."""
    loaded: list[str] = []
    plugins_dir = LIB_ROOT / "themes" / "plugins"
    if plugins_dir.exists() and plugins_dir.is_dir():
        for py in sorted(plugins_dir.glob("*.py")):
            if py.name.startswith("_"):
                continue
            if _load_plugin_file(py):
                loaded.append(str(py))

    custom_mod = (theme.get("plugins") or {}).get("custom_module")
    if custom_mod:
        raw_p = Path(str(custom_mod))
        t_path = theme_path or (Path(theme["_theme_path"]) if theme.get("_theme_path") else None)
        cands: list[Path] = []
        if raw_p.is_absolute():
            cands.append(raw_p)
            if raw_p.suffix != ".py":
                cands.append(raw_p.with_suffix(".py"))
        else:
            bases = [b for b in [t_path.parent if t_path else None, plugins_dir] if b is not None]
            for base in bases:
                cands.append(base / raw_p)
                if raw_p.suffix != ".py":
                    cands.append((base / raw_p).with_suffix(".py"))
        target = find_first_existing(cands)
        if target is None:
            raise FileNotFoundError(
                f"Configured plugins.custom_module {custom_mod!r} not found (checked {[str(c) for c in cands]})"
            )
        if _load_plugin_file(target):
            loaded.append(str(target))
    return loaded


# ---------------------------------------------------------------------------
# Input Ingestion & Timing Hygiene (Supports All Band Project Layouts)
# ---------------------------------------------------------------------------
def load_master_duration(proj_dir: Path, manifest: dict[str, Any], probe_override: Path | None = None) -> float:
    for p in ([probe_override] if probe_override else []) + [proj_dir / "audio" / "probe.json", proj_dir / "probe.json"]:
        if p and p.exists():
            dur = read_json(p).get("format", {}).get("duration")
            if dur is not None:
                return float(dur)
    for k in ("master_duration_sec", "format_duration_sec", "duration_sec"):
        if manifest.get(k) is not None:
            return float(manifest[k])
    chs = manifest.get("chapters") or []
    ends = [float(c.get("end_sec", c.get("end", 0.0))) for c in chs if isinstance(c, dict)]
    return max(ends) if ends else DEFAULT_FALLBACK_DURATION_SEC


def _is_explicit_relative(item: dict[str, Any]) -> bool:
    tb = str(item.get("timebase") or "").strip().lower()
    return tb in ("rel", "relative", "chapter") or bool(item.get("is_relative"))


def load_ocr_bottom_collision_spans(ocr_dir: Path | None, ch_start_map: dict[str, float]) -> list[tuple[int, int]]:
    """Read manual ``<proj>/ocr/*.json`` bottom-collision spans using explicit abs/rel timestamp fields."""
    if not ocr_dir or not ocr_dir.exists():
        return []
    spans: list[tuple[int, int]] = []
    for jp in sorted(ocr_dir.glob("*.json")):
        try:
            data = read_json(jp)
        except Exception:
            continue
        items = data if isinstance(data, list) else []
        if isinstance(data, dict):
            for k in ("collision_spans", "bottom_collisions", "frames", "events", "detections", "chapters"):
                if isinstance(data.get(k), list):
                    items.extend(data[k])
        for it in items:
            if not isinstance(it, dict):
                continue
            ch_id = normalize_chapter_id(it.get("chapter_id") or it.get("chapter") or "")
            ch_s = ch_start_map.get(ch_id, 0.0)
            has_bot = bool(it.get("bottom_collision") or it.get("avoid_bottom"))
            y_max = it.get("y_max") if it.get("y_max") is not None else (
                it.get("bbox_y_max") if it.get("bbox_y_max") is not None else it.get("max_y")
            )
            if y_max is not None and float(y_max) >= 835.0:
                has_bot = True
            for box in (it.get("boxes") or it.get("regions") or []):
                if isinstance(box, dict) and float(box.get("y2", box.get("y_max", 0))) >= 835.0:
                    has_bot = True
            if not has_bot:
                continue

            if "abs_start" in it and "abs_end" in it:
                s, e = float(it["abs_start"]), float(it["abs_end"])
            elif "abs_start_sec" in it and "abs_end_sec" in it:
                s, e = float(it["abs_start_sec"]), float(it["abs_end_sec"])
            elif "rel_start" in it and "rel_end" in it:
                s, e = ch_s + float(it["rel_start"]), ch_s + float(it["rel_end"])
            elif "rel_start_sec" in it and "rel_end_sec" in it:
                s, e = ch_s + float(it["rel_start_sec"]), ch_s + float(it["rel_end_sec"])
            elif "start_sec" in it and "end_sec" in it:
                off = ch_s if _is_explicit_relative(it) else 0.0
                s, e = off + float(it["start_sec"]), off + float(it["end_sec"])
            elif "start" in it and "end" in it:
                s, e = ch_s + float(it["start"]), ch_s + float(it["end"])
            elif "abs_ts_sec" in it or "abs_timestamp_sec" in it:
                t = float(it.get("abs_ts_sec", it.get("abs_timestamp_sec", 0.0)))
                s, e = max(0.0, t - 2.0), t + 2.0
            elif "rel_ts_sec" in it or "rel_timestamp_sec" in it:
                t = ch_s + float(it.get("rel_ts_sec", it.get("rel_timestamp_sec", 0.0)))
                s, e = max(0.0, t - 2.0), t + 2.0
            elif "ts_sec" in it or "timestamp_sec" in it:
                off = ch_s if _is_explicit_relative(it) else 0.0
                t = off + float(it.get("ts_sec", it.get("timestamp_sec", 0.0)))
                s, e = max(0.0, t - 2.0), t + 2.0
            else:
                continue
            if e > s:
                spans.append((sec_to_cs(s), sec_to_cs(e)))
    return spans


def classify_song_cue_kind(b_line: dict[str, Any]) -> str:
    for val in (str(b_line.get("style") or "").strip().lower(), str(b_line.get("type") or "lyric").strip().lower()):
        if val in ("climax", "chorus", "rap", "shout", "whisper", "spoken", "chorus_bg", "vocable", "relay", "narration"):
            return val
    return "lyric"


def classify_non_song_kind(item: dict[str, Any], ch_type: str) -> str:
    tt = str(item.get("track_type") or item.get("style") or item.get("type") or "").strip().lower()
    if tt in ("relay", "spoken_intro", "lyric_relay"):
        return "relay"
    if tt in ("narration", "vtr", "monologue", "opening_vtr", "interlude_narration", "poetic"):
        return "narration"
    if tt in ("mc", "mc_encore", "curtain_call", "talk", "farewell"):
        return "mc"
    ct = ch_type.lower()
    if "relay" in ct or "spoken_intro" in ct:
        return "relay"
    if "narrat" in ct or "vtr" in ct or "interlude" in ct:
        return "narration"
    return "mc"


def _split_text_at_ratio(text: str, ratio: float) -> tuple[str, str]:
    s = text.strip()
    if not s:
        return "", ""
    if len(s) == 1:
        return s, ""
    target = max(1, min(len(s) - 1, int(round(len(s) * ratio))))
    best_pos: int | None = None
    best_dist = len(s) + 1
    for i, ch in enumerate(s):
        if ch in _ZH_SPLIT_PUNCT:
            # Prefer splitting right after punctuation (or on whitespace)
            left = s[:i].strip()
            right = s[i + 1 :].strip()
            if left and right:
                dist = abs(i - target)
                if dist < best_dist:
                    best_dist = dist
                    best_pos = i
    if best_pos is not None:
        return s[:best_pos].strip(" ，,、；;/"), s[best_pos + 1 :].strip(" ，,、；;/")
    return s[:target].strip(), s[target:].strip()


def split_bilingual_clauses(ja_full: str, zh_full: str, split_info: dict[str, Any]) -> tuple[str, str, str, str]:
    """Split a live-split bilingual line into two clauses without silently dropping JA or ZH text."""
    ja_full = ja_full.strip()
    zh_full = zh_full.strip()
    ja1 = str(split_info.get("first_part_ja") or "").strip()
    ja2 = str(split_info.get("second_part_ja") or "").strip()

    if not ja1 and ja2 and ja_full:
        if ja_full.endswith(ja2):
            ja1 = ja_full[: -len(ja2)].strip()
        elif ja2 in ja_full:
            ja1 = ja_full[: ja_full.rfind(ja2)].strip()
        else:
            ja1 = ja_full
    elif ja1 and not ja2 and ja_full:
        if ja_full.startswith(ja1):
            ja2 = ja_full[len(ja1) :].strip()
    elif not ja1 and not ja2 and ja_full:
        ja1, ja2 = _split_text_at_ratio(ja_full, 0.5)

    ratio = 0.5
    if ja1 and ja2:
        ratio = max(0.2, min(0.8, len(ja1) / float(len(ja1) + len(ja2))))

    zh1 = str(split_info.get("first_part_zh") or "").strip()
    zh2 = str(split_info.get("second_part_zh") or "").strip()
    if zh_full:
        if not zh1 and zh2:
            if zh_full.endswith(zh2):
                zh1 = zh_full[: -len(zh2)].strip(" ，,、；;/")
            elif zh2 in zh_full:
                zh1 = zh_full[: zh_full.rfind(zh2)].strip(" ，,、；;/")
        elif zh1 and not zh2:
            if zh_full.startswith(zh1):
                zh2 = zh_full[len(zh1) :].strip(" ，,、；;/")

        if not zh1 and not zh2:
            zh1, zh2 = _split_text_at_ratio(zh_full, ratio)
        elif not zh1:
            # zh2 matched the entire string or wasn't a substring; fall back to clean split
            c1, c2 = _split_text_at_ratio(zh_full, ratio)
            zh1, zh2 = (c1, c2) if (c1 and c2) else (zh_full, zh2)
        elif not zh2:
            c1, c2 = _split_text_at_ratio(zh_full, ratio)
            zh1, zh2 = (c1, c2) if (c1 and c2) else (zh1, zh_full)

    return ja1, zh1, ja2, zh2


def build_song_cues(
    ch_id: str,
    bilingual: dict[str, Any],
    aligned: dict[str, Any],
    ch_start_sec: float,
    max_dur_cs: int,
    diagnostics: dict[str, Any],
) -> list[TimedCue]:
    b_lines = bilingual.get("lines") or []
    a_lines = aligned.get("lines") or []
    if len(b_lines) != len(a_lines):
        raise ValueError(f"{ch_id}: line count mismatch bilingual ({len(b_lines)}) vs aligned ({len(a_lines)})")
    a_by_idx = {int(x["idx"]): x for x in a_lines}
    cues: list[TimedCue] = []
    idx_spans: dict[int, tuple[int, int]] = {}

    for b_line in b_lines:
        idx = int(b_line["idx"])
        a_line = a_by_idx[idx]
        if a_line.get("live_omitted") or b_line.get("live_omitted"):
            diagnostics["live_omitted_skipped"].append({"chapter_id": ch_id, "idx": idx})
            continue
        abs_s = float(a_line["abs_start"]) if "abs_start" in a_line else ch_start_sec + float(a_line["start"])
        abs_e = float(a_line["abs_end"]) if "abs_end" in a_line else ch_start_sec + float(a_line["end"])
        s_cs = max(0, min(max(0, max_dur_cs - HARD_MIN_DURATION_CS), sec_to_cs(abs_s)))
        e_cs = max(s_cs + 1, min(max_dur_cs, sec_to_cs(abs_e)))

        kind = classify_song_cue_kind(b_line)
        ja = str(b_line.get("ja", "")).strip()
        zh = str(b_line.get("zh", "")).strip()
        speaker = str(b_line.get("speaker") or "").strip()
        is_p2_flag = bool(b_line.get("is_climax_p2") or a_line.get("is_climax_p2"))

        split_info = a_line.get("live_split_second_part")
        if isinstance(split_info, dict) and "second_abs_start" in split_info and "second_abs_end" in split_info:
            ja1, zh1, ja2, zh2 = split_bilingual_clauses(ja, zh, split_info)
            s2_cs = max(0, min(max(0, max_dur_cs - HARD_MIN_DURATION_CS), sec_to_cs(float(split_info["second_abs_start"]))))
            e2_cs = max(s2_cs + 1, min(max_dur_cs, sec_to_cs(float(split_info["second_abs_end"]))))
            cues.append(TimedCue(ch_id, idx, kind, s_cs, e_cs, ja1, zh1, speaker, "bottom", str(a_line.get("method", "")) + "+split1", a_line.get("confidence"), False))
            cues.append(TimedCue(ch_id, idx, kind, s2_cs, e2_cs, ja2, zh2, speaker, "bottom", str(a_line.get("method", "")) + "+split2", a_line.get("confidence"), bool(split_info.get("is_climax", True))))
            idx_spans[idx] = (s_cs, e2_cs)
            continue

        slot = str(b_line.get("track_slot") or "bottom")
        cues.append(TimedCue(ch_id, idx, kind, s_cs, e_cs, ja, zh, speaker, slot, str(a_line.get("method", "")), a_line.get("confidence"), is_p2_flag))
        idx_spans[idx] = (s_cs, e_cs)

    leads = [c for c in cues if c.kind != "chorus_bg"]
    for cue in cues:
        if cue.kind == "chorus_bg" and cue.track_slot == "bottom":
            if any(cue.start_cs < ld.end_cs and cue.end_cs > ld.start_cs for ld in leads):
                cue.track_slot = "top_bg"
                diagnostics["chorus_bg_routed_top"].append({"chapter_id": ch_id, "idx": cue.idx})

    # Place sfx_events with strict [0, max_dur_cs] & >= MIN_DURATION_CS bounds
    a_sfx_map = {
        (int(x["after_idx"]), int(x["before_idx"])): x
        for x in (aligned.get("sfx_events") or [])
        if "after_idx" in x and "before_idx" in x
    }
    for sfx in bilingual.get("sfx_events") or []:
        if "abs_start" in sfx and "abs_end" in sfx and "after_idx" not in sfx:
            s_cs = max(0, min(max(0, max_dur_cs - MIN_DURATION_CS), sec_to_cs(float(sfx["abs_start"]))))
            e_cs = max(s_cs + MIN_DURATION_CS, min(max_dur_cs, sec_to_cs(float(sfx["abs_end"]))))
            slot = str(sfx.get("track_slot") or "bottom")
            cues.append(TimedCue(ch_id, -1, "sfx", s_cs, e_cs, str(sfx.get("ja", "")).strip(), str(sfx.get("zh", "")).strip(), str(sfx.get("speaker") or ""), slot, "sfx_direct"))
            continue
        ai, bi = int(sfx["after_idx"]), int(sfx["before_idx"])
        if ai not in idx_spans or bi not in idx_spans:
            continue
        t_after = max(0, min(max_dur_cs, idx_spans[ai][1]))
        t_before = max(0, min(max_dur_cs, idx_spans[bi][0]))
        gap = t_before - t_after
        asfx = a_sfx_map.get((ai, bi))
        placed_bottom = False
        if asfx and "abs_start" in asfx and "abs_end" in asfx and gap >= MIN_DURATION_CS + SFX_GAP_PAD_CS:
            s_lo = t_after + SFX_GAP_PAD_CS
            s_hi = min(max_dur_cs - MIN_DURATION_CS, t_before - MIN_DURATION_CS)
            if s_lo <= s_hi:
                s_cs = max(s_lo, min(s_hi, sec_to_cs(float(asfx["abs_start"]))))
                e_cs = min(t_before, max_dur_cs, max(s_cs + MIN_DURATION_CS, sec_to_cs(float(asfx["abs_end"]))))
                slot = "bottom"
                placed_bottom = True
        if not placed_bottom:
            if gap >= MIN_DURATION_CS + 2 * SFX_GAP_PAD_CS:
                dur = min(SFX_MAX_CS, max(SFX_MIN_CS, min(SFX_IDEAL_CS, gap - 2 * SFX_GAP_PAD_CS)))
                dur = min(dur, gap - 2 * SFX_GAP_PAD_CS)
                mid = (t_after + t_before) // 2
                s_lo = t_after + SFX_GAP_PAD_CS
                s_hi = min(max_dur_cs - MIN_DURATION_CS, t_before - SFX_GAP_PAD_CS - MIN_DURATION_CS)
                s_cs = max(s_lo, min(s_hi, mid - dur // 2))
                e_cs = min(t_before - SFX_GAP_PAD_CS, max_dur_cs, max(s_cs + MIN_DURATION_CS, s_cs + dur))
                slot = "bottom"
            else:
                center = (t_after + t_before) // 2
                s_cs = max(0, min(max(0, max_dur_cs - MIN_DURATION_CS), center - SFX_MIN_CS // 2))
                e_cs = min(max_dur_cs, max(s_cs + MIN_DURATION_CS, s_cs + SFX_MIN_CS))
                slot = "sfx_upper"
        cues.append(TimedCue(ch_id, -1, "sfx", s_cs, e_cs, str(sfx.get("ja", "")).strip(), str(sfx.get("zh", "")).strip(), str(sfx.get("speaker") or ""), slot, "sfx"))

    for ex in aligned.get("live_extra_lines") or []:
        ja_ex, zh_ex = str(ex.get("ja", "")).strip(), str(ex.get("zh", "")).strip()
        if not ja_ex and not zh_ex:
            continue
        abs_s = float(ex["abs_start"]) if "abs_start" in ex else ch_start_sec + float(ex.get("rel_start", ex.get("start", 0.0)))
        abs_e = float(ex["abs_end"]) if "abs_end" in ex else ch_start_sec + float(ex.get("rel_end", ex.get("end", 0.0)))
        s_cs = max(0, min(max(0, max_dur_cs - HARD_MIN_DURATION_CS), sec_to_cs(abs_s)))
        e_cs = max(s_cs + 1, min(max_dur_cs, sec_to_cs(abs_e)))
        ex_kind = classify_song_cue_kind(ex) if (ex.get("type") or ex.get("style")) else "spoken"
        cues.append(TimedCue(ch_id, -100 - int(ex.get("extra_idx", 0)), ex_kind, s_cs, e_cs, ja_ex, zh_ex, str(ex.get("speaker") or "").strip(), "bottom", str(ex.get("method", "live_extra"))))
    return cues


def extract_non_song_items(obj: Any) -> list[dict[str, Any]]:
    if isinstance(obj, list):
        return obj
    if not isinstance(obj, dict):
        return []
    for k in ("segments", "lines", "cues", "items"):
        val = obj.get(k)
        if isinstance(val, list):
            if val and isinstance(val[0], dict) and ("lines" in val[0] or "segments" in val[0] or "cues" in val[0]):
                flat: list[dict[str, Any]] = []
                for grp in val:
                    for it in (grp.get("lines") or grp.get("segments") or grp.get("cues") or []):
                        m = dict(it)
                        for fk in ("chapter_id", "chapter", "mc_id", "track_type"):
                            if fk not in m and fk in grp:
                                m[fk] = grp[fk]
                        flat.append(m)
                return flat
            return val
    return []


def build_non_song_cues(
    items: list[dict[str, Any]],
    fallback_ch: str,
    ch_start_map: dict[str, float],
    ch_type_map: dict[str, str],
    ocr_bottom_spans: list[tuple[int, int]],
    max_dur_cs: int,
    diagnostics: dict[str, Any],
) -> list[TimedCue]:
    cues: list[TimedCue] = []
    for pos, it in enumerate(items):
        if it.get("skip") or it.get("live_omitted"):
            continue
        ja, zh = str(it.get("ja", "")).strip(), str(it.get("zh", "")).strip()
        if not ja and not zh:
            continue
        ch_id = normalize_chapter_id(it.get("chapter_id") or it.get("chapter") or it.get("mc_id") or fallback_ch)
        ch_start = ch_start_map.get(ch_id, 0.0)
        ch_type = ch_type_map.get(ch_id, "mc")

        if "abs_start" in it and "abs_end" in it:
            abs_s, abs_e = float(it["abs_start"]), float(it["abs_end"])
        elif "abs_start_sec" in it and "abs_end_sec" in it:
            abs_s, abs_e = float(it["abs_start_sec"]), float(it["abs_end_sec"])
        elif "rel_start" in it and "rel_end" in it:
            abs_s, abs_e = ch_start + float(it["rel_start"]), ch_start + float(it["rel_end"])
        elif "rel_start_sec" in it and "rel_end_sec" in it:
            abs_s, abs_e = ch_start + float(it["rel_start_sec"]), ch_start + float(it["rel_end_sec"])
        elif "start_sec" in it and "end_sec" in it:
            off = ch_start if _is_explicit_relative(it) else 0.0
            abs_s, abs_e = off + float(it["start_sec"]), off + float(it["end_sec"])
        else:
            abs_s = ch_start + float(it.get("start", 0.0))
            abs_e = ch_start + float(it.get("end", 0.0))

        s_cs = max(0, min(max(0, max_dur_cs - HARD_MIN_DURATION_CS), sec_to_cs(abs_s)))
        e_cs = max(s_cs + 1, min(max_dur_cs, sec_to_cs(abs_e)))
        kind = classify_non_song_kind(it, ch_type)
        speaker = str(it.get("speaker") or "").strip()

        slot = "bottom"
        if kind == "narration":
            pos_hint = str(it.get("position") or it.get("slot") or "").strip().lower()
            if pos_hint in ("top", "top_narr") or any(s_cs < b and e_cs > a for a, b in ocr_bottom_spans):
                slot = "top_narr"
                diagnostics["narration_routed_top"].append({"chapter_id": ch_id, "idx": int(it.get("idx", pos))})
        cues.append(TimedCue(ch_id, int(it.get("idx", pos)), kind, s_cs, e_cs, ja, zh, speaker, slot, str(it.get("method", kind))))
    return cues


def enforce_track_hygiene(cues: list[TimedCue], max_dur_cs: int, diagnostics: dict[str, Any]) -> None:
    """Fixpoint hygiene guaranteeing 0 overlaps, 0 `<45cs` cues, 0 OOB, and 0 order inversions per slot."""
    slots: dict[str, list[TimedCue]] = {}
    for c in cues:
        slots.setdefault(c.track_slot, []).append(c)

    for grp in slots.values():
        if not grp:
            continue
        for _ in range(10):
            grp.sort(key=lambda c: (c.start_cs, c.end_cs, c.chapter_id, c.idx))
            n = len(grp)

            # Pass 1: forward overlap resolution & minimum duration guarantee
            for i in range(n):
                cur = grp[i]
                cur.start_cs = max(0, min(max_dur_cs, cur.start_cs))
                cur.end_cs = max(cur.start_cs + 1, min(max_dur_cs, cur.end_cs))
                if i > 0:
                    prev = grp[i - 1]
                    if prev.end_cs > cur.start_cs:
                        diagnostics["overlaps_trimmed"] += 1
                        mid = (prev.end_cs + cur.start_cs) // 2
                        if mid >= prev.start_cs + MIN_DURATION_CS and cur.end_cs - mid >= MIN_DURATION_CS:
                            prev.end_cs = cur.start_cs = mid
                        elif cur.start_cs >= prev.start_cs + MIN_DURATION_CS:
                            prev.end_cs = cur.start_cs
                        else:
                            prev.end_cs = prev.start_cs + MIN_DURATION_CS
                            cur.start_cs = prev.end_cs
                if cur.end_cs - cur.start_cs < MIN_DURATION_CS:
                    cur.end_cs = cur.start_cs + MIN_DURATION_CS
                    diagnostics["short_durations_extended"] += 1

            # Pass 2: backward clamping pass from max_dur_cs reserving >= MIN_DURATION_CS per trailing cue
            if grp[-1].end_cs > max_dur_cs:
                grp[-1].end_cs = max_dur_cs
            if grp[-1].end_cs - grp[-1].start_cs < MIN_DURATION_CS:
                grp[-1].start_cs = max(0, grp[-1].end_cs - MIN_DURATION_CS)
            for i in range(n - 2, -1, -1):
                nxt = grp[i + 1]
                if grp[i].end_cs > nxt.start_cs:
                    grp[i].end_cs = nxt.start_cs
                if grp[i].end_cs - grp[i].start_cs < MIN_DURATION_CS:
                    grp[i].start_cs = max(0, grp[i].end_cs - MIN_DURATION_CS)

            # Pass 3: verify invariants (fixpoint check)
            grp.sort(key=lambda c: (c.start_cs, c.end_cs, c.chapter_id, c.idx))
            ok = True
            for i, cur in enumerate(grp):
                if cur.start_cs < 0 or cur.end_cs > max_dur_cs or cur.end_cs - cur.start_cs < MIN_DURATION_CS:
                    ok = False
                    break
                if i + 1 < n and cur.end_cs > grp[i + 1].start_cs:
                    ok = False
                    break
            if ok:
                break


# ---------------------------------------------------------------------------
# Decoration Plugin Registry 1: Dividers (100% Rule #10 Zero-Origin)
# ---------------------------------------------------------------------------
@register_divider("gothic_filigree")
def _div_gothic_filigree(
    out: list[AssEvent], s_cs: int, e_cs: int, jp_raw: str, zh_raw: str,
    y: int, mode: str, fi: int, fo: int, theme: dict[str, Any], freg: FontRegistry, accent_bgr: str = "",
) -> None:
    fad = f"\\fad({fi},{fo})"
    dur_ms = max(200, (e_cs - s_cs) * 10)
    climax = (mode == "climax")
    soft = (mode == "soft_chorus")
    w_est = max(est_text_px(zh_raw, 52, 2.5), est_text_px(jp_raw, 38, 1.8))
    hw = int(max(165, min(320, w_est * 0.36)))
    hw8 = hw * 8
    if soft:
        wp = f"m 0 5 l {hw8} 0 l {hw8 * 2} 5 l {hw8} 10"
        out.append(AssEvent(1, s_cs, e_cs, "FX_Draw", "", f"{{\\an5\\pos(960,{y}){fad}\\1c&H1C0A22&\\1a&H50&\\bord1.0\\3c&H1C0A22&\\3a&H60&\\blur1.4\\shad0\\p4}}{wp}", 22))
        out.append(AssEvent(2, s_cs, e_cs, "FX_Draw", "", f"{{\\an5\\pos(960,{y}){fad}\\1c&HC8B8D8&\\1a&H30&\\bord0\\blur0.3\\shad0\\p4}}{wp}", 23))
        return
    gap8 = 14 * 8
    wp = f"m 0 6 l {hw8 - gap8} 0 l {hw8 - gap8} 12 m {hw8 + gap8} 0 l {hw8 * 2} 6 l {hw8 + gap8} 12"
    bloom = min(280, max(120, dur_ms // 3))
    clip = f"\\clip({960 - 18},{y - 12},{960 + 18},{y + 12})\\t(0,{bloom},0.6,\\clip({960 - hw - 10},{y - 12},{960 + hw + 10},{y + 12}))"
    out.append(AssEvent(1, s_cs, e_cs, "FX_Draw", "", f"{{\\an5\\pos(960,{y}){fad}{clip}\\1c&H18081E&\\1a&H40&\\bord1.2\\3c&H18081E&\\3a&H50&\\blur1.5\\shad0\\p4}}{wp}", 22))
    wcol = "&H82BCE4&" if climax else (accent_bgr if mode == "relay" and accent_bgr else "&HAAC8DE&")
    out.append(AssEvent(2, s_cs, e_cs, "FX_Draw", "", f"{{\\an5\\pos(960,{y}){fad}{clip}\\1c{wcol}\\1a&H18&\\bord0\\blur0.3\\shad0\\p4}}{wp}", 23))
    dp = "m 40 0 l 80 40 l 40 80 l 0 40"
    pulse = "\\fscx135\\fscy135\\t(0,220,\\fscx125\\fscy125)\\t(220,700,\\fscx100\\fscy100)" if climax else ""
    out.append(AssEvent(1, s_cs, e_cs, "FX_Draw", "", f"{{\\an5\\pos(960,{y}){fad}{pulse}\\1c&H381CD0&\\1a&H34&\\bord3.2\\3c&H381CD0&\\3a&H54&\\blur4.5\\shad0\\p4}}{dp}", 24))
    out.append(AssEvent(3, s_cs, e_cs, "FX_Draw", "", f"{{\\an5\\pos(960,{y}){fad}{pulse}\\1c&H4622E4&\\bord0.8\\3c&H96CBE6&\\blur0.3\\shad0\\p4}}{dp}", 25))


@register_divider("soundwave_eq")
def _div_soundwave_eq(
    out: list[AssEvent], s_cs: int, e_cs: int, jp_raw: str, zh_raw: str,
    y: int, mode: str, fi: int, fo: int, theme: dict[str, Any], freg: FontRegistry, accent_bgr: str = "",
) -> None:
    fad = f"\\fad({fi},{fo})"
    dur_ms = max(200, (e_cs - s_cs) * 10)
    climax = (mode == "climax")
    soft = (mode == "soft_chorus")
    w_est = max(est_text_px(zh_raw, 48, 2.2, 0.58), est_text_px(jp_raw, 36, 1.6, 0.58))
    hw = int(max(210, min(360, w_est * 0.42)))
    if soft:
        hw8 = hw * 8
        sl = f"m 0 6 l {hw8} 0 l {hw8 * 2} 6 l {hw8} 12"
        out.append(AssEvent(1, s_cs, e_cs, "FX_Draw", "", f"{{\\an5\\pos(960,{y}){fad}\\1c&H100A0E&\\1a&H48&\\bord1.0\\3c&HFFE500&\\3a&H70&\\blur2.0\\shad0\\p4}}{sl}", 22))
        out.append(AssEvent(2, s_cs, e_cs, "FX_Draw", "", f"{{\\an5\\pos(960,{y}){fad}\\1c&HD8F4FF&\\1a&H28&\\bord0\\blur0.3\\shad0\\p4}}{sl}", 23))
        return
    S, cx, cy = 8, hw * 8, 11 * 8
    wg = 56 * S
    cp = [
        f"m 0 {cy} l {cx - wg} {cy - 10} l {cx - wg - 16} {cy + 10} l 12 {cy + 2}",
        f"m {cx + wg + 16} {cy - 10} l {2 * cx} {cy} l {2 * cx - 12} {cy + 2} l {cx + wg} {cy + 10}",
    ]
    mp: list[str] = []
    for idx, h_px, col in [(0, 18, "m"), (-1, 13, "c"), (1, 13, "c"), (-2, 16, "m"), (2, 16, "m"), (-3, 9, "c"), (3, 9, "c"), (-4, 12, "c"), (4, 12, "c"), (-5, 6, "c"), (5, 6, "c")]:
        bx, hh = cx + idx * 9 * S - 2 * S, (h_px * S) // 2
        poly = f"m {bx + 6} {cy - hh} l {bx + 4 * S + 6} {cy - hh} l {bx + 4 * S - 6} {cy + hh} l {bx - 6} {cy + hh}"
        (mp if col == "m" else cp).append(poly)
    sw_c, sw_m = " ".join(cp), " ".join(mp)
    x0, y0 = 960 - hw, y - 11
    bloom = min(260, max(120, dur_ms // 3))
    clip = f"\\clip({960 - 58},{y - 18},{960 + 58},{y + 18})\\t(0,{bloom},0.55,\\clip({x0 - 16},{y - 18},{960 + hw + 16},{y + 18}))"
    if mode == "relay" and accent_bgr:
        wcol, pcol, pglow = accent_bgr, "&HFFFFFF&", accent_bgr
    elif climax:
        wcol, pcol, pglow = "&H5018FF&", "&HFFFFFF&", "&H4224FF&"
    else:
        wcol, pcol, pglow = "&HFFE500&", "&H7A1EFF&", "&H7A1EFF&"
    out.append(AssEvent(1, s_cs, e_cs, "FX_Draw", "", f"{{\\an7\\pos({x0},{y0}){fad}{clip}\\1c{wcol}\\1a&H4E&\\bord2.4\\3c{wcol}\\3a&H66&\\blur4.5\\shad0\\p4}}{sw_c}", 22))
    out.append(AssEvent(1, s_cs, e_cs, "FX_Draw", "", f"{{\\an7\\pos({x0},{y0}){fad}\\1c{pglow}\\1a&H30&\\bord3.4\\3c{pglow}\\3a&H50&\\blur5.5\\shad0\\p4}}{sw_m}", 23))
    out.append(AssEvent(2, s_cs, e_cs, "FX_Draw", "", f"{{\\an7\\pos({x0},{y0}){fad}{clip}\\1c{wcol}\\1a&H06&\\bord0.7\\3c&H10080C&\\blur0.2\\shad0\\p4}}{sw_c}", 24))
    out.append(AssEvent(3, s_cs, e_cs, "FX_Draw", "", f"{{\\an7\\pos({x0},{y0}){fad}\\1c{pcol}\\1a&H00&\\bord0.7\\3c&H10080C&\\blur0.2\\shad0\\p4}}{sw_m}", 25))


@register_divider("seam_stitch")
def _div_seam_stitch(
    out: list[AssEvent], s_cs: int, e_cs: int, jp_raw: str, zh_raw: str,
    y: int, mode: str, fi: int, fo: int, theme: dict[str, Any], freg: FontRegistry, accent_bgr: str = "",
) -> None:
    fad = f"\\fad({fi},{fo})"
    dur_ms = max(200, (e_cs - s_cs) * 10)
    climax = (mode == "climax")
    soft = (mode == "soft_chorus")
    _, jp_ttf, _ = freg.role_font("jp")
    _, zh_ttf, _ = freg.role_font("zh")
    w_est = max(freg.measure_ttf_px(zh_raw, zh_ttf, 50, 2.4), freg.measure_ttf_px(jp_raw, jp_ttf, 38, 1.8))
    hw = int(max(195, min(350, w_est * 0.40)))
    S, cx, cy, x0, y0 = 8, hw * 8, 9 * 8, 960 - hw, y - 9
    if soft:
        sl = f"m 0 {cy} l {cx} {cy - 5} l {2 * cx} {cy} l {cx} {cy + 5}"
        out.append(AssEvent(1, s_cs, e_cs, "FX_Draw", "div_bg", f"{{\\an7\\pos({x0},{y0}){fad}\\1c&H20140A&\\1a&H4C&\\bord1.0\\3c&H20140A&\\blur1.4\\shad0\\p4}}{sl}", 20))
        out.append(AssEvent(2, s_cs, e_cs, "FX_Draw", "div_bg", f"{{\\an7\\pos({x0},{y0}){fad}\\1c&HE6D4BE&\\1a&H2C&\\bord0\\blur0.2\\shad0\\p4}}{sl}", 21))
        return
    gap = 18 * S
    wings = f"m 0 {cy} l {cx - gap} {cy - 6} l {cx - gap} {cy + 6} m {cx + gap} {cy - 6} l {2 * cx} {cy} l {cx + gap} {cy + 6}"
    ticks = " ".join(
        f"m {cx + sgn * d * S - 6} {cy - 26} l {cx + sgn * d * S + 12} {cy - 26} l {cx + sgn * d * S + 6} {cy + 26} l {cx + sgn * d * S - 12} {cy + 26}"
        for sgn in (-1, 1) for d in (42, 74, 106)
    )
    ko = f"m {cx} {cy - 52} l {cx + 52} {cy} l {cx} {cy + 52} l {cx - 52} {cy} m {cx} {cy - 32} l {cx - 32} {cy} l {cx} {cy + 32} l {cx + 32} {cy}"
    kc = f"m {cx} {cy - 20} l {cx + 20} {cy} l {cx} {cy + 20} l {cx - 20} {cy}"
    bloom = min(300, max(120, dur_ms // 3))
    clip = f"\\clip({960 - 24},{y - 14},{960 + 24},{y + 14})\\t(0,{bloom},0.6,\\clip({x0 - 14},{y - 14},{960 + hw + 14},{y + 14}))"
    if mode == "relay":
        ab = accent_bgr or "&HDDBB77&"
        wcol, tcol, gcol, ccol = "&HF0E4D6&", ab, ab, ab
    elif climax:
        wcol, tcol, gcol, ccol = "&HFAECDC&", "&HDDBB77&", "&HDDBB77&", "&HFFFFFF&"
    else:
        wcol, tcol, gcol, ccol = "&HE8D6C0&", "&HDDBB77&", "&HBB8833&", "&HDDBB77&"
    out.append(AssEvent(1, s_cs, e_cs, "FX_Draw", "div_a", f"{{\\an7\\pos({x0},{y0}){fad}{clip}\\1c&H24160A&\\1a&H3E&\\bord1.3\\3c&H24160A&\\3a&H50&\\blur1.8\\shad0\\p4}}{wings}", 20))
    out.append(AssEvent(2, s_cs, e_cs, "FX_Draw", "div_a", f"{{\\an7\\pos({x0},{y0}){fad}{clip}\\1c{wcol}\\1a&H12&\\bord0\\blur0.3\\shad0\\p4}}{wings}", 21))
    out.append(AssEvent(2, s_cs, e_cs, "FX_Draw", "div_a", f"{{\\an7\\pos({x0},{y0}){fad}{clip}\\1c{tcol}\\1a&H16&\\bord0.5\\3c&H221409&\\blur0.2\\shad0\\p4}}{ticks}", 22))
    out.append(AssEvent(1, s_cs, e_cs, "FX_Draw", "div_a", f"{{\\an7\\pos({x0},{y0}){fad}\\1c{gcol}\\1a&H32&\\bord3.6\\3c{gcol}\\3a&H50&\\blur5.0\\shad0\\p4}}{ko}", 23))
    out.append(AssEvent(2, s_cs, e_cs, "FX_Draw", "div_a", f"{{\\an7\\pos({x0},{y0}){fad}\\1c&HF0E4D6&\\bord0.6\\3c&H24160A&\\blur0.2\\shad0\\p4}}{ko}", 24))
    out.append(AssEvent(3, s_cs, e_cs, "FX_Draw", "div_a", f"{{\\an7\\pos({x0},{y0}){fad}\\1c{ccol}\\bord0.4\\3c&H24160A&\\blur0.2\\shad0\\p4}}{kc}", 25))


@register_divider("rose_thorn")
def _div_rose_thorn(
    out: list[AssEvent], s_cs: int, e_cs: int, jp_raw: str, zh_raw: str,
    y: int, mode: str, fi: int, fo: int, theme: dict[str, Any], freg: FontRegistry, accent_bgr: str = "",
) -> None:
    fad = f"\\fad({fi},{fo})"
    dur_ms = max(200, (e_cs - s_cs) * 10)
    climax = (mode == "climax")
    soft = (mode == "soft_chorus")
    _, jp_ttf, _ = freg.role_font("jp")
    _, zh_ttf, _ = freg.role_font("zh")
    w_est = max(freg.measure_ttf_px(zh_raw, zh_ttf, 51, 2.4), freg.measure_ttf_px(jp_raw, jp_ttf, 38, 1.8))
    hw = int(max(190, min(350, w_est * 0.40)))
    S, cx, cy, x0, y0 = 8, hw * 8, 10 * 8, 960 - hw, y - 10
    if soft:
        sl = f"m 0 {cy} l {cx} {cy - 5} l {2 * cx} {cy} l {cx} {cy + 5}"
        out.append(AssEvent(1, s_cs, e_cs, "FX_Draw", "div_r", f"{{\\an7\\pos({x0},{y0}){fad}\\1c&H281108&\\1a&H4C&\\bord1.0\\3c&HBA581A&\\blur1.6\\shad0\\p4}}{sl}", 20))
        out.append(AssEvent(2, s_cs, e_cs, "FX_Draw", "div_r", f"{{\\an7\\pos({x0},{y0}){fad}\\1c&HF2DEC8&\\1a&H28&\\bord0\\blur0.2\\shad0\\p4}}{sl}", 21))
        return
    gap = 20 * S
    wings = (
        f"m 0 {cy} l {cx - gap} {cy - 7} l {cx - gap} {cy + 7} "
        f"m {cx + gap} {cy - 7} l {2 * cx} {cy} l {cx + gap} {cy + 7} "
        f"m {cx - 72 * S} {cy} l {cx - 56 * S} {cy - 28} l {cx - 60 * S} {cy} "
        f"m {cx + 72 * S} {cy} l {cx + 56 * S} {cy + 28} l {cx + 60 * S} {cy}"
    )
    rose_o = f"m {cx} {cy - 58} l {cx + 58} {cy} l {cx} {cy + 58} l {cx - 58} {cy} m {cx} {cy - 36} l {cx - 36} {cy} l {cx} {cy + 36} l {cx + 36} {cy}"
    rose_i = f"m {cx} {cy - 24} l {cx + 24} {cy} l {cx} {cy + 24} l {cx - 24} {cy}"
    bloom = min(280, max(120, dur_ms // 3))
    clip = f"\\clip({960 - 24},{y - 16},{960 + 24},{y + 16})\\t(0,{bloom},0.6,\\clip({x0 - 14},{y - 16},{960 + hw + 14},{y + 16}))"
    if mode == "relay" and accent_bgr:
        wcol, gcol, ccol = "&HF2DEC8&", accent_bgr, accent_bgr
    elif climax:
        wcol, gcol, ccol = "&HFFF0DC&", "&HCC44CC&", "&HFFFFFF&"
    else:
        wcol, gcol, ccol = "&HF2DEC8&", "&HBA581A&", "&HE68A38&"
    out.append(AssEvent(1, s_cs, e_cs, "FX_Draw", "div_r", f"{{\\an7\\pos({x0},{y0}){fad}{clip}\\1c&H281108&\\1a&H3E&\\bord1.3\\3c&HBA581A&\\3a&H50&\\blur1.8\\shad0\\p4}}{wings}", 20))
    out.append(AssEvent(2, s_cs, e_cs, "FX_Draw", "div_r", f"{{\\an7\\pos({x0},{y0}){fad}{clip}\\1c{wcol}\\1a&H10&\\bord0\\blur0.2\\shad0\\p4}}{wings}", 21))
    out.append(AssEvent(1, s_cs, e_cs, "FX_Draw", "div_r", f"{{\\an7\\pos({x0},{y0}){fad}\\1c{gcol}\\1a&H2E&\\bord3.8\\3c{gcol}\\3a&H4E&\\blur5.2\\shad0\\p4}}{rose_o}", 22))
    out.append(AssEvent(2, s_cs, e_cs, "FX_Draw", "div_r", f"{{\\an7\\pos({x0},{y0}){fad}\\1c&HF2DEC8&\\bord0.6\\3c&H281108&\\blur0.2\\shad0\\p4}}{rose_o}", 23))
    out.append(AssEvent(3, s_cs, e_cs, "FX_Draw", "div_r", f"{{\\an7\\pos({x0},{y0}){fad}\\1c{ccol}\\bord0.5\\3c&HF2DEC8&\\blur0.2\\shad0\\p4}}{rose_i}", 24))


@register_divider("thorn_slash")
def _div_thorn_slash(
    out: list[AssEvent], s_cs: int, e_cs: int, jp_raw: str, zh_raw: str,
    y: int, mode: str, fi: int, fo: int, theme: dict[str, Any], freg: FontRegistry, accent_bgr: str = "",
) -> None:
    fad = f"\\fad({fi},{fo})"
    dur_ms = max(200, (e_cs - s_cs) * 10)
    climax = (mode == "climax")
    soft = (mode == "soft_chorus")
    _, jp_ttf, _ = freg.role_font("jp")
    _, zh_ttf, _ = freg.role_font("zh")
    w_est = max(freg.measure_ttf_px(zh_raw, zh_ttf, 49, 2.2), freg.measure_ttf_px(jp_raw, jp_ttf, 36, 1.4))
    hw = int(max(200, min(360, w_est * 0.42)))
    S, cx, cy, x0, y0 = 8, hw * 8, 11 * 8, 960 - hw, y - 11
    if soft:
        sl = f"m 0 {cy} l {cx} {cy - 6} l {2 * cx} {cy} l {cx} {cy + 6}"
        out.append(AssEvent(1, s_cs, e_cs, "FX_Draw", "div_t", f"{{\\an7\\pos({x0},{y0}){fad}\\1c&H141012&\\1a&H44&\\bord1.2\\3c&H3300E6&\\3a&H64&\\blur1.8\\shad0\\p4}}{sl}", 20))
        out.append(AssEvent(2, s_cs, e_cs, "FX_Draw", "div_t", f"{{\\an7\\pos({x0},{y0}){fad}\\1c&HFAFAFA&\\1a&H24&\\bord0\\blur0.2\\shad0\\p4}}{sl}", 21))
        return
    wg = 42 * S
    blades = (
        f"m 0 {cy} l {cx - wg} {cy - 10} l {cx - wg - 20} {cy + 10} l 12 {cy + 4} "
        f"m {cx + wg + 20} {cy - 10} l {2 * cx} {cy} l {2 * cx - 12} {cy + 4} l {cx + wg} {cy + 10}"
    )
    thorns = (
        f"m {cx - 28 * S} {cy + 6} l {cx - 18 * S} {cy - 54} l {cx - 10 * S} {cy + 8} "
        f"m {cx - 10 * S} {cy + 12} l {cx} {cy - 68} l {cx + 10 * S} {cy + 12} "
        f"m {cx + 10 * S} {cy + 8} l {cx + 18 * S} {cy - 54} l {cx + 28 * S} {cy + 6}"
    )
    bloom = min(220, max(100, dur_ms // 3))
    clip = f"\\clip({960 - 48},{y - 18},{960 + 48},{y + 18})\\t(0,{bloom},0.55,\\clip({x0 - 16},{y - 18},{960 + hw + 16},{y + 18}))"
    if mode == "relay" and accent_bgr:
        bcol, tcol, tglow = "&HFAFAFA&", accent_bgr, accent_bgr
    elif climax:
        bcol, tcol, tglow = "&H33CCFF&", "&H33CCFF&", "&H3300E6&"
    else:
        bcol, tcol, tglow = "&HFAFAFA&", "&H3300E6&", "&H3300E6&"
    out.append(AssEvent(1, s_cs, e_cs, "FX_Draw", "div_t", f"{{\\an7\\pos({x0},{y0}){fad}{clip}\\1c&H3300E6&\\1a&H44&\\bord2.6\\3c&H3300E6&\\3a&H5C&\\blur4.5\\shad0\\p4}}{blades}", 20))
    out.append(AssEvent(2, s_cs, e_cs, "FX_Draw", "div_t", f"{{\\an7\\pos({x0},{y0}){fad}{clip}\\1c{bcol}\\bord0.6\\3c&H141012&\\blur0.2\\shad0\\p4}}{blades}", 21))
    out.append(AssEvent(1, s_cs, e_cs, "FX_Draw", "div_t", f"{{\\an7\\pos({x0},{y0}){fad}\\1c{tglow}\\1a&H2A&\\bord3.6\\3c{tglow}\\3a&H48&\\blur5.5\\shad0\\p4}}{thorns}", 22))
    out.append(AssEvent(3, s_cs, e_cs, "FX_Draw", "div_t", f"{{\\an7\\pos({x0},{y0}){fad}\\1c{tcol}\\bord0.7\\3c&H141012&\\blur0.2\\shad0\\p4}}{thorns}", 23))


@register_divider("custom_vector")
def _div_custom_vector(
    out: list[AssEvent], s_cs: int, e_cs: int, jp_raw: str, zh_raw: str,
    y: int, mode: str, fi: int, fo: int, theme: dict[str, Any], freg: FontRegistry, accent_bgr: str = "",
) -> None:
    """Declarative JSON-driven vector divider (`theme['vector_specs']['divider']`) with auto Rule #10 enforcement."""
    spec = (theme.get("vector_specs") or {}).get("divider") or {}
    fad = f"\\fad({fi},{fo})"
    dur_ms = max(200, (e_cs - s_cs) * 10)
    _, jp_ttf, _ = freg.role_font("jp")
    _, zh_ttf, _ = freg.role_font("zh")

    zh_fs = int(spec.get("zh_fs", 48))
    zh_fsp = float(spec.get("zh_fsp", 2.0))
    jp_fs = int(spec.get("jp_fs", 36))
    jp_fsp = float(spec.get("jp_fsp", 1.6))
    w_est = max(freg.measure_text(zh_raw, zh_ttf, zh_fs, zh_fsp), freg.measure_text(jp_raw, jp_ttf, jp_fs, jp_fsp))
    hw = int(max(int(spec.get("min_hw", 180)), min(int(spec.get("max_hw", 350)), w_est * float(spec.get("width_ratio", 0.40)))))

    default_p_scale = max(1, int(spec.get("p_scale", 4)))
    default_an = int(spec.get("an", 5))
    half_h_px = int(spec.get("half_height_px", 10))

    raw_paths = spec.get("soft_paths") if (mode == "soft_chorus" and spec.get("soft_paths")) else spec.get("paths")
    if not raw_paths:
        # Sensible zero-origin hairline diamond fallback
        raw_paths = [
            {
                "path": "m 0 {cy} l {cx} 0 l {w} {cy} l {cx} {h}",
                "layer": 1, "sort_order": 20, "color": "&H181018&", "alpha": "&H48&",
                "bord": 1.2, "bord_color": "&H181018&", "blur": 1.6, "bloom": True,
            },
            {
                "path": "m 0 {cy} l {cx} 0 l {w} {cy} l {cx} {h}",
                "layer": 2, "sort_order": 21, "color": "&HE8E8F0&",
                "color_climax": "&HFFFFFF&", "color_relay": "{MEMBER_BAR}",
                "alpha": "&H14&", "bord": 0, "blur": 0.3, "bloom": True,
            },
        ]

    for idx, ps in enumerate(raw_paths):
        an = int(ps.get("an", default_an))
        p_scale = max(1, int(ps.get("p_scale", default_p_scale)))
        S = 1 << (p_scale - 1)
        cx = hw * S
        cy = half_h_px * S
        fmt_vars = {"hw": hw, "hw_s": cx, "cx": cx, "cy": cy, "w": 2 * cx, "h": 2 * cy, "S": S, "s": S}
        path_str = str(ps["path"]).format(**fmt_vars)
        if an != 7:
            path_str = normalize_p_zero(path_str)

        if mode == "climax" and ps.get("color_climax"):
            col = str(ps["color_climax"])
        elif mode == "relay" and ps.get("color_relay"):
            col = str(ps["color_relay"])
        else:
            col = str(ps.get("color", "&HFFFFFF&"))
        col = col.replace("{MEMBER_BAR}", accent_bgr or "&HFFFFFF&")

        bord_col = str(ps.get("bord_color", col)).replace("{MEMBER_BAR}", accent_bgr or "&HFFFFFF&")
        tags = f"\\1c{col}"
        if ps.get("alpha"):
            tags += f"\\1a{ps['alpha']}"
        bord = float(ps.get("bord", 0))
        tags += f"\\bord{bord:g}"
        if bord > 0:
            tags += f"\\3c{bord_col}"
            if ps.get("bord_alpha"):
                tags += f"\\3a{ps['bord_alpha']}"
        tags += f"\\blur{float(ps.get('blur', 0.3)):g}\\shad0"
        if ps.get("extra_tags"):
            tags += str(ps["extra_tags"])

        px = (960 - hw + int(ps.get("dx", 0))) if an == 7 else (960 + int(ps.get("dx", 0)))
        py = (y - half_h_px + int(ps.get("dy", 0))) if an == 7 else (y + int(ps.get("dy", 0)))

        clip = ""
        if ps.get("bloom") and mode != "soft_chorus":
            bloom_ms = min(int(ps.get("bloom_max_ms", 280)), max(120, dur_ms // 3))
            b_hw = int(ps.get("bloom_init_hw", 22))
            pad_y = max(14, half_h_px + 6)
            clip = (
                f"\\clip({960 - b_hw},{y - pad_y},{960 + b_hw},{y + pad_y})"
                f"\\t(0,{bloom_ms},0.6,\\clip({960 - hw - 16},{y - pad_y},{960 + hw + 16},{y + pad_y}))"
            )

        out.append(AssEvent(
            int(ps.get("layer", 2)),
            s_cs, e_cs, "FX_Draw", str(ps.get("actor", "div_cv")),
            f"{{\\an{an}\\pos({px},{py}){fad}{clip}{tags}\\p{p_scale}}}{path_str}",
            int(ps.get("sort_order", 20 + idx)),
        ))


def render_divider(
    out: list[AssEvent],
    plugin: str,
    s_cs: int,
    e_cs: int,
    jp_raw: str,
    zh_raw: str,
    y: int,
    mode: str,
    fi: int,
    fo: int,
    theme: dict[str, Any],
    freg: FontRegistry,
    accent_bgr: str = "",
) -> None:
    if mode == "narr_thread":
        fad = f"\\fad({fi},{fo})"
        hw8 = 160 * 8
        thread_p = f"m 0 4 l {hw8} 0 l {2 * hw8} 4 l {hw8} 8"
        out.append(AssEvent(2, s_cs, e_cs, "FX_Draw", "narr_th", f"{{\\an7\\pos({960 - 160},{y}){fad}\\1c&HDDBB77&\\1a&H3E&\\bord0\\blur0.4\\shad0\\p4}}{thread_p}", 17))
        return
    if plugin not in DIVIDER_PLUGINS:
        load_external_plugins(theme)
    fn = DIVIDER_PLUGINS.get(plugin)
    if fn is None:
        raise KeyError(f"Unknown divider plugin {plugin!r}; registered: {sorted(DIVIDER_PLUGINS)}")
    fn(out, s_cs, e_cs, jp_raw, zh_raw, y, mode, fi, fo, theme, freg, accent_bgr=accent_bgr)


# ---------------------------------------------------------------------------
# Decoration Plugin Registry 2: Speaker Badges (100% Rule #7 & Rule #10)
# ---------------------------------------------------------------------------
@register_speaker_badge("opera_crest")
def _badge_opera_crest(
    out: list[AssEvent], s_cs: int, e_cs: int, speaker_raw: str,
    y: int, fi: int, fo: int, actor: str, theme: dict[str, Any], freg: FontRegistry,
) -> tuple[str, str]:
    """Ave Mujica: vector diamond crest flanking Spoken_Tag (Rule #7 vector-only, Rule #10 zero-origin)."""
    fad = f"\\fad({fi},{fo})"
    en_fam, en_ttf, _ = freg.role_font("en")
    en_bi_ttf = freg.resolve_face_ttf(en_fam, True, True) or en_ttf
    cid, disp_zh, disp_en, text_bgr, bar_bgr = resolve_member(speaker_raw, theme)
    label_raw = (disp_en or disp_zh) if cid != "other" else speaker_raw.strip()
    if not label_raw:
        return (text_bgr, bar_bgr)
    safe_actor = freg.cmap_safe_span(
        escape_ass_text(label_raw), en_bi_ttf, f"\\fn{en_fam}\\b1\\i1\\fs25\\fsp2.6",
    )
    txt_w = freg.measure_ttf_px(label_raw, en_bi_ttf, 25, 2.6)
    hw = int(round(txt_w / 2.0))
    crest = f"{{\\fn{en_fam}\\b1\\i1\\fs25\\fsp2.6\\c&H9ED0EA&}}{safe_actor}"
    # Flanking Rule #10 zero-origin vector diamonds (replaces Unicode ❖)
    dp = normalize_p_zero("m 36 0 l 72 36 l 36 72 l 0 36")
    dy = y - 12
    for dx in (-hw - 20, hw + 20):
        out.append(AssEvent(1, s_cs, e_cs, "FX_Draw", actor, f"{{\\an5\\pos({960 + dx},{dy}){fad}\\1c&H4216C0&\\1a&H44&\\bord3.0\\3c&H4216C0&\\3a&H60&\\blur4.2\\shad0\\p4}}{dp}", 17))
        out.append(AssEvent(3, s_cs, e_cs, "FX_Draw", actor, f"{{\\an5\\pos({960 + dx},{dy}){fad}\\1c&H8EC4E0&\\bord0.6\\3c&H18061C&\\blur0.2\\shad0\\p4}}{dp}", 18))
    out.append(AssEvent(0, s_cs, e_cs, "Spoken_Tag", actor, f"{{\\an2\\pos(960,{y}){fad}\\1a&HFF&\\3c&H4216C0&\\3a&H4C&\\bord5.2\\blur7.5\\shad0}}{crest}", 18))
    out.append(AssEvent(2, s_cs, e_cs, "Spoken_Tag", actor, f"{{\\an2\\pos(960,{y}){fad}\\blur0.5}}{crest}", 19))
    return ("&H9ED0EA&", bar_bgr if cid not in ("", "other") else "&H8EC4E0&")


@register_speaker_badge("cyber_pill")
def _badge_cyber_pill(
    out: list[AssEvent], s_cs: int, e_cs: int, speaker_raw: str,
    y: int, fi: int, fo: int, actor: str, theme: dict[str, Any], freg: FontRegistry,
) -> tuple[str, str]:
    fad = f"\\fad({fi},{fo})"
    en_fam, en_ttf, en_b = freg.role_font("en")
    cid, disp_zh, disp_en, text_bgr, bar_bgr = resolve_member(speaker_raw, theme)
    disp_label = (disp_en or disp_zh) if cid != "other" else speaker_raw.strip()
    if not disp_label:
        return (text_bgr, bar_bgr)
    spk_esc = freg.cmap_safe_span(escape_ass_text(disp_label), en_ttf, f"\\fn{en_fam}{en_b}\\fs22\\fsp2.2")
    txt_w = freg.measure_ttf_px(disp_label, en_ttf, 22, 2.2)
    pw = int(max(168, min(460, txt_w + 84)))
    hpw = pw // 2
    pill = normalize_p_zero(f"m 14 0 l {pw} 0 l {pw - 14} 36 l 0 36")
    cl = normalize_p_zero("m 18 0 l 26 0 l 8 18 l 26 36 l 18 36 l 0 18")
    cr = normalize_p_zero("m 0 0 l 8 0 l 26 18 l 8 36 l 0 36 l 18 18")
    out.append(AssEvent(0, s_cs, e_cs, "FX_Draw", actor, f"{{\\an5\\pos(960,{y}){fad}\\1c&H14061C&\\1a&H24&\\bord1.4\\3c&H7A1EFF&\\blur0.5\\shad0\\p1}}{pill}", 16))
    out.append(AssEvent(2, s_cs, e_cs, "FX_Draw", actor, f"{{\\an5\\pos({960 - hpw - 22},{y}){fad}\\1c{text_bgr}\\bord0.5\\3c&H10080C&\\blur0.3\\shad0\\p1}}{cl}", 17))
    out.append(AssEvent(2, s_cs, e_cs, "FX_Draw", actor, f"{{\\an5\\pos({960 + hpw + 22},{y}){fad}\\1c{text_bgr}\\bord0.5\\3c&H10080C&\\blur0.3\\shad0\\p1}}{cr}", 17))
    out.append(AssEvent(1, s_cs, e_cs, "Speaker_Tag", actor, f"{{\\an5\\pos(960,{y - 1}){fad}\\fs22\\1a&HFF&\\3c{text_bgr}\\3a&H44&\\bord4.5\\blur6.5\\shad0}}{spk_esc}", 18))
    out.append(AssEvent(3, s_cs, e_cs, "Speaker_Tag", actor, f"{{\\an5\\pos(960,{y - 1}){fad}\\fs22\\c{text_bgr}\\blur0.3}}{spk_esc}", 19))
    return (text_bgr, bar_bgr)


@register_speaker_badge("mini_eq")
def _badge_mini_eq(
    out: list[AssEvent], s_cs: int, e_cs: int, speaker_raw: str,
    y: int, fi: int, fo: int, actor: str, theme: dict[str, Any], freg: FontRegistry,
) -> tuple[str, str]:
    fad = f"\\fad({fi},{fo})"
    en_fam, en_ttf, en_b = freg.role_font("en")
    cid, disp_zh, disp_en, text_bgr, bar_bgr = resolve_member(speaker_raw, theme)
    disp_label = (disp_en or disp_zh) if cid != "other" else speaker_raw.strip()
    if not disp_label:
        return (text_bgr, bar_bgr)
    spk_esc = freg.cmap_safe_span(escape_ass_text(disp_label), en_ttf, f"\\fn{en_fam}{en_b}\\fs24\\fsp2.2")
    spk_w = freg.measure_ttf_px(disp_label, en_ttf, 24, 2.2)
    tot_w = 18 + 10 + spk_w
    eq_cx = int(round(960 - tot_w / 2 + 9))
    txt_x = int(round(960 - tot_w / 2 + 28))
    mini_eq = normalize_p_zero("m 0 8 l 4 8 l 4 19 l 0 19 m 7 0 l 11 0 l 11 23 l 7 23 m 14 5 l 18 5 l 18 20 l 14 20")
    out.append(AssEvent(0, s_cs, e_cs, "FX_Draw", actor, f"{{\\an5\\pos({eq_cx},{y}){fad}\\1c&H08040A&\\1a&H48&\\bord4.0\\3c&H08040A&\\3a&H58&\\blur5.0\\shad0\\p1}}{mini_eq}", 18))
    out.append(AssEvent(2, s_cs, e_cs, "FX_Draw", actor, f"{{\\an5\\pos({eq_cx},{y}){fad}\\1c{text_bgr}\\bord0.8\\3c&H10080C&\\blur0.2\\shad0\\p1}}{mini_eq}", 19))
    out.append(AssEvent(0, s_cs, e_cs, "Speaker_Tag", actor, f"{{\\an4\\pos({txt_x},{y}){fad}\\fs24\\fsp2.2\\1a&HFF&\\3c&H08040A&\\3a&H40&\\bord4.8\\blur5.5\\shad0}}{spk_esc}", 20))
    out.append(AssEvent(2, s_cs, e_cs, "Speaker_Tag", actor, f"{{\\an4\\pos({txt_x},{y}){fad}\\fs24\\fsp2.2\\c{text_bgr}\\3c&H0C060A&\\bord2.2\\blur0.2}}{spk_esc}", 21))
    return (text_bgr, bar_bgr)


def _format_zh_en_badge_text(
    disp_zh: str, disp_en: str, en_fs: int, freg: FontRegistry,
) -> tuple[str, float]:
    zh_fam, zh_ttf, zh_b = freg.role_font("zh")
    en_fam, en_ttf, en_b = freg.role_font("en")
    zh_esc = freg.cmap_safe_span(escape_ass_text(disp_zh), zh_ttf, f"\\fn{zh_fam}{zh_b}\\fs26\\fsp1.6")
    if disp_en:
        en_esc = freg.cmap_safe_span(escape_ass_text(disp_en), en_ttf, f"\\fn{en_fam}{en_b}\\fs{en_fs}\\fsp1.4")
        spk_txt = f"{{\\fn{zh_fam}{zh_b}\\fs26\\fsp1.6}}{zh_esc}{{\\fn{zh_fam}{zh_b}\\fs22\\fsp0}} · {{\\fn{en_fam}{en_b}\\fs{en_fs}\\fsp1.4}}{en_esc}"
        spk_w = (
            freg.measure_ttf_px(disp_zh, zh_ttf, 26, 1.6)
            + freg.measure_ttf_px(" · ", zh_ttf, 22, 0.0)
            + freg.measure_ttf_px(disp_en, en_ttf, en_fs, 1.4)
        )
    else:
        spk_txt = f"{{\\fn{zh_fam}{zh_b}\\fs26\\fsp1.6}}{zh_esc}"
        spk_w = freg.measure_ttf_px(disp_zh, zh_ttf, 26, 1.6)
    return spk_txt, spk_w


@register_speaker_badge("punk_tape")
def _badge_punk_tape(
    out: list[AssEvent], s_cs: int, e_cs: int, speaker_raw: str,
    y: int, fi: int, fo: int, actor: str, theme: dict[str, Any], freg: FontRegistry,
) -> tuple[str, str]:
    fad = f"\\fad({fi},{fo})"
    _, disp_zh, disp_en, text_bgr, bar_bgr = resolve_member(speaker_raw, theme)
    if not disp_zh and not speaker_raw:
        return (text_bgr, bar_bgr)
    spk_txt, spk_w = _format_zh_en_badge_text(disp_zh, disp_en, 23, freg)
    tw = int(max(180, min(460, spk_w + 68)))
    tape = normalize_p_zero(f"m 12 0 l {tw} 0 l {tw - 12} 34 l 0 34")
    sp_l = normalize_p_zero("m 14 0 l 22 0 l 8 17 l 22 34 l 14 34 l 0 17")
    sp_r = normalize_p_zero("m 0 0 l 8 0 l 22 17 l 8 34 l 0 34 l 14 17")
    out.append(AssEvent(0, s_cs, e_cs, "FX_Draw", actor, f"{{\\an5\\pos(960,{y}){fad}\\1c&H141012&\\1a&H20&\\bord1.4\\3c{bar_bgr}\\blur0.4\\shad0\\p1}}{tape}", 10))
    out.append(AssEvent(2, s_cs, e_cs, "FX_Draw", actor, f"{{\\an5\\pos({960 - tw // 2 - 18},{y}){fad}\\1c{bar_bgr}\\bord0.6\\3c&H100810&\\blur0.2\\shad0\\p1}}{sp_l}", 11))
    out.append(AssEvent(2, s_cs, e_cs, "FX_Draw", actor, f"{{\\an5\\pos({960 + tw // 2 + 18},{y}){fad}\\1c{bar_bgr}\\bord0.6\\3c&H100810&\\blur0.2\\shad0\\p1}}{sp_r}", 11))
    out.append(AssEvent(1, s_cs, e_cs, "Speaker_Tag", actor, f"{{\\an5\\pos(960,{y}){fad}\\1a&HFF&\\3c&H0A060C&\\3a&H34&\\bord4.6\\blur5.5\\shad0}}{spk_txt}", 12))
    out.append(AssEvent(3, s_cs, e_cs, "Speaker_Tag", actor, f"{{\\an5\\pos(960,{y}){fad}\\c{text_bgr}\\blur0.2}}{spk_txt}", 13))
    return (text_bgr, bar_bgr)


def _badge_flanking_bars(
    out: list[AssEvent], s_cs: int, e_cs: int, speaker_raw: str,
    y: int, fi: int, fo: int, actor: str, theme: dict[str, Any], freg: FontRegistry,
    l_bar: str, r_bar: str, bg_c: str,
) -> tuple[str, str]:
    fad = f"\\fad({fi},{fo})"
    _, disp_zh, disp_en, text_bgr, bar_bgr = resolve_member(speaker_raw, theme)
    if not disp_zh and not speaker_raw:
        return (text_bgr, bar_bgr)
    spk_txt, spk_w = _format_zh_en_badge_text(disp_zh, disp_en, 24, freg)
    hspk = int(round(spk_w / 2))
    out.append(AssEvent(1, s_cs, e_cs, "FX_Draw", actor, f"{{\\an5\\pos({960 - hspk - 30},{y}){fad}\\1c{bar_bgr}\\bord0.8\\3c{bg_c}\\blur0.2\\shad0\\p1}}{l_bar}", 10))
    out.append(AssEvent(1, s_cs, e_cs, "FX_Draw", actor, f"{{\\an5\\pos({960 + hspk + 30},{y}){fad}\\1c{bar_bgr}\\bord0.8\\3c{bg_c}\\blur0.2\\shad0\\p1}}{r_bar}", 10))
    out.append(AssEvent(0, s_cs, e_cs, "Speaker_Tag", actor, f"{{\\an5\\pos(960,{y}){fad}\\1a&HFF&\\3c&H140C06&\\3a&H34&\\bord4.8\\blur5.5\\shad0}}{spk_txt}", 11))
    out.append(AssEvent(2, s_cs, e_cs, "Speaker_Tag", actor, f"{{\\an5\\pos(960,{y}){fad}\\c{text_bgr}\\blur0.3}}{spk_txt}", 12))
    return (text_bgr, bar_bgr)


@register_speaker_badge("member_stitch")
def _badge_member_stitch(
    out: list[AssEvent], s_cs: int, e_cs: int, speaker_raw: str,
    y: int, fi: int, fo: int, actor: str, theme: dict[str, Any], freg: FontRegistry,
) -> tuple[str, str]:
    return _badge_flanking_bars(
        out, s_cs, e_cs, speaker_raw, y, fi, fo, actor, theme, freg,
        normalize_p_zero("m 0 4 l 36 4 l 36 6 l 0 6 m 42 0 l 47 5 l 42 10 l 37 5"),
        normalize_p_zero("m 5 0 l 10 5 l 5 10 l 0 5 m 11 4 l 47 4 l 47 6 l 11 6"),
        "&H181008&",
    )


@register_speaker_badge("rose_crest")
def _badge_rose_crest(
    out: list[AssEvent], s_cs: int, e_cs: int, speaker_raw: str,
    y: int, fi: int, fo: int, actor: str, theme: dict[str, Any], freg: FontRegistry,
) -> tuple[str, str]:
    return _badge_flanking_bars(
        out, s_cs, e_cs, speaker_raw, y, fi, fo, actor, theme, freg,
        normalize_p_zero("m 0 6 l 32 5 l 32 7 l 0 6 m 40 0 l 47 6 l 40 12 l 33 6"),
        normalize_p_zero("m 7 0 l 14 6 l 7 12 l 0 6 m 15 5 l 47 6 l 15 7"),
        "&H200E08&",
    )


@register_speaker_badge("custom_vector")
def _badge_custom_vector(
    out: list[AssEvent], s_cs: int, e_cs: int, speaker_raw: str,
    y: int, fi: int, fo: int, actor: str, theme: dict[str, Any], freg: FontRegistry,
) -> tuple[str, str]:
    """Declarative JSON-driven speaker badge (`theme['vector_specs']['speaker_badge']`) with auto Rule #10 enforcement."""
    spec = (theme.get("vector_specs") or {}).get("speaker_badge") or {}
    fad = f"\\fad({fi},{fo})"
    cid, disp_zh, disp_en, text_bgr, bar_bgr = resolve_member(speaker_raw, theme)
    if not disp_zh and not disp_en and not speaker_raw:
        return (text_bgr, bar_bgr)

    disp_mode = str(spec.get("display_mode") or (theme.get("members_config") or {}).get("display_mode") or "zh_en").lower()
    en_fam, en_ttf, en_b = freg.role_font("en")
    if disp_mode in ("stage", "raw_stage", "en"):
        lbl = (disp_en or disp_zh) if cid != "other" else speaker_raw.strip()
        fs = int(spec.get("fs", 24))
        fsp = float(spec.get("fsp", 2.0))
        spk_txt = freg.cmap_safe_span(escape_ass_text(lbl), en_ttf, f"\\fn{en_fam}{en_b}\\fs{fs}\\fsp{fsp}")
        spk_w = freg.measure_ttf_px(lbl, en_ttf, fs, fsp)
    else:
        spk_txt, spk_w = _format_zh_en_badge_text(disp_zh or speaker_raw.strip(), disp_en, int(spec.get("en_fs", 24)), freg)

    hw = int(round(spk_w / 2.0))
    pw = int(max(int(spec.get("min_w", 160)), min(int(spec.get("max_w", 460)), spk_w + int(spec.get("pad_w", 64)))))
    hpw = pw // 2
    default_p_scale = max(1, int(spec.get("p_scale", 1)))
    default_an = int(spec.get("an", 5))

    raw_paths = spec.get("paths") or [
        {
            "path": "m 0 0 l {pw} 0 l {pw} 34 l 0 34",
            "side": "center", "layer": 0, "sort_order": 10,
            "color": "&H141016&", "alpha": "&H24&", "bord": 1.2, "bord_color": "{MEMBER_BAR}", "blur": 0.4,
        },
    ]

    for idx, ps in enumerate(raw_paths):
        an = int(ps.get("an", default_an))
        p_scale = max(1, int(ps.get("p_scale", default_p_scale)))
        S = 1 << (p_scale - 1)
        fmt_vars = {"hw": hw, "pw": pw, "hpw": hpw, "cx": hpw * S, "cy": int(ps.get("cy", 17)) * S, "S": S, "s": S}
        path_str = str(ps["path"]).format(**fmt_vars)
        if an != 7:
            path_str = normalize_p_zero(path_str)
        side = str(ps.get("side", "center")).lower()
        gap = int(ps.get("offset_x", 24))
        if side == "left":
            px = 960 - hw - gap
        elif side == "right":
            px = 960 + hw + gap
        else:
            px = 960 + int(ps.get("dx", 0))
        py = y + int(ps.get("dy", 0))

        col = str(ps.get("color", "{MEMBER_BAR}")).replace("{MEMBER_BAR}", bar_bgr).replace("{MEMBER_TEXT}", text_bgr)
        bcol = str(ps.get("bord_color", "&H100810&")).replace("{MEMBER_BAR}", bar_bgr).replace("{MEMBER_TEXT}", text_bgr)
        tags = f"\\1c{col}"
        if ps.get("alpha"):
            tags += f"\\1a{ps['alpha']}"
        bord = float(ps.get("bord", 0.8))
        tags += f"\\bord{bord:g}"
        if bord > 0:
            tags += f"\\3c{bcol}"
            if ps.get("bord_alpha"):
                tags += f"\\3a{ps['bord_alpha']}"
        tags += f"\\blur{float(ps.get('blur', 0.3)):g}\\shad0"
        out.append(AssEvent(
            int(ps.get("layer", 1)), s_cs, e_cs, "FX_Draw", actor,
            f"{{\\an{an}\\pos({px},{py}){fad}{tags}\\p{p_scale}}}{path_str}",
            int(ps.get("sort_order", 10 + idx)),
        ))

    style_name = str(spec.get("style", "Speaker_Tag"))
    glow_3c = str(spec.get("glow_color", "&H100810&")).replace("{MEMBER_BAR}", bar_bgr).replace("{MEMBER_TEXT}", text_bgr)
    out.append(AssEvent(1, s_cs, e_cs, style_name, actor, f"{{\\an5\\pos(960,{y}){fad}\\1a&HFF&\\3c{glow_3c}\\3a&H34&\\bord4.6\\blur5.5\\shad0}}{spk_txt}", 14))
    out.append(AssEvent(3, s_cs, e_cs, style_name, actor, f"{{\\an5\\pos(960,{y}){fad}\\c{text_bgr}\\blur0.2}}{spk_txt}", 15))
    return (text_bgr, bar_bgr)


def render_speaker_badge(
    out: list[AssEvent],
    badge: str,
    s_cs: int,
    e_cs: int,
    speaker_raw: str,
    y: int,
    fi: int,
    fo: int,
    actor: str,
    theme: dict[str, Any],
    freg: FontRegistry,
) -> tuple[str, str]:
    if badge not in SPEAKER_BADGE_PLUGINS:
        load_external_plugins(theme)
    fn = SPEAKER_BADGE_PLUGINS.get(badge)
    if fn is None:
        raise KeyError(f"Unknown speaker_badge plugin {badge!r}; registered: {sorted(SPEAKER_BADGE_PLUGINS)}")
    return fn(out, s_cs, e_cs, speaker_raw, y, fi, fo, actor, theme, freg)


# ---------------------------------------------------------------------------
# Decoration Plugin Registry 3: Title Cards (Strict <0.01s Chapter Alignment)
# ---------------------------------------------------------------------------
def _resolve_card_spans(
    cards: list[dict[str, Any]],
    plugin: str,
    first_vocal_by_ch: dict[str, int],
    max_dur_cs: int,
) -> list[tuple[int, int, int, int, dict[str, Any]]]:
    """Resolve card start/end spans aligned strictly (<0.01s) to chapter timestamps unless `offset_sec` is set."""
    resolved: list[tuple[int, int, int, int, dict[str, Any]]] = []
    for card in cards:
        kind = str(card.get("kind") or card.get("type") or "song").strip().lower()
        ch_id = normalize_chapter_id(card.get("chapter_id") or card.get("chapter") or "")
        ts = float(card.get("timestamp_sec") if "timestamp_sec" in card else card.get("start_sec", 0.0))
        offset_sec = float(card.get("offset_sec", 0.0))
        s_cs = sec_to_cs(ts + offset_sec)

        if plugin == "cyber_hud":
            dmap = {"opening": (8.5, 360, 560), "interlude": (7.0, 300, 480), "remix": (7.0, 300, 480), "vtr": (7.0, 300, 480), "se": (7.0, 300, 480), "solo": (7.5, 300, 500), "ending": (8.5, 360, 620), "curtain_call": (8.5, 360, 620)}
            ddur, fi, fo = dmap.get(kind, (7.0, 260, 460))
        elif plugin == "baroque_opera":
            dmap = {"opening": (8.0, 480, 680), "solo": (7.5, 400, 600), "ending": (9.0, 500, 750), "curtain_call": (9.0, 500, 750)}
            ddur, fi, fo = dmap.get(kind, (7.0, 380, 580))
        elif plugin == "punk_thorn":
            ddur = 8.0 if kind in ("opening", "ending", "curtain_call") else 7.0
            fi, fo = (240, 440) if kind in ("opening", "ending", "curtain_call") else (200, 380)
        else:
            ddur = 8.5 if kind in ("opening", "ending", "curtain_call") else (6.5 if kind in ("interlude", "vtr") else 7.2)
            fi, fo = (420, 620) if kind in ("opening", "ending", "curtain_call") else (360, 500)

        dur_cs = int(round(float(card.get("duration_sec", ddur)) * 100))
        min_dur = min(100, max(MIN_DURATION_CS, max_dur_cs))
        s_cs = max(0, min(max(0, max_dur_cs - MIN_DURATION_CS), s_cs))
        e_cs = min(max_dur_cs, max(s_cs + MIN_DURATION_CS, s_cs + max(min_dur, dur_cs)))
        resolved.append((s_cs, e_cs, fi, fo, dict(card, _kind=kind, _ch_id=ch_id)))

    # Sort and enforce strict zero overlap + >= MIN_DURATION_CS across cards
    resolved.sort(key=lambda x: x[0])
    n = len(resolved)
    for i in range(n - 1):
        s_cs, e_cs, fi, fo, cc = resolved[i]
        ns_cs, ne_cs, nfi, nfo, ncc = resolved[i + 1]
        if e_cs > ns_cs:
            if ns_cs - s_cs >= MIN_DURATION_CS:
                e_cs = ns_cs
                resolved[i] = (s_cs, e_cs, fi, fo, cc)
            else:
                e_cs = min(max_dur_cs, s_cs + MIN_DURATION_CS)
                resolved[i] = (s_cs, e_cs, fi, fo, cc)
                ns_cs = e_cs
                ne_cs = max(ns_cs + MIN_DURATION_CS, ne_cs)
                resolved[i + 1] = (ns_cs, min(max_dur_cs, ne_cs), nfi, nfo, ncc)
    # Backward pass if any trailing card got pushed to max_dur_cs
    if n > 0:
        s_cs, e_cs, fi, fo, cc = resolved[-1]
        if e_cs > max_dur_cs:
            e_cs = max_dur_cs
        if e_cs - s_cs < MIN_DURATION_CS:
            s_cs = max(0, e_cs - MIN_DURATION_CS)
        resolved[-1] = (s_cs, e_cs, fi, fo, cc)
        for i in range(n - 2, -1, -1):
            s_cs, e_cs, fi, fo, cc = resolved[i]
            nxt_s = resolved[i + 1][0]
            if e_cs > nxt_s:
                e_cs = nxt_s
            if e_cs - s_cs < MIN_DURATION_CS:
                s_cs = max(0, e_cs - MIN_DURATION_CS)
            resolved[i] = (s_cs, e_cs, fi, fo, cc)
    return resolved


def _delayed_start(s_cs: int, e_cs: int, delay_cs: int) -> int:
    return max(s_cs, min(e_cs - MIN_DURATION_CS, s_cs + delay_cs))


def _format_performers_credits(card: dict[str, Any], kind: str, cred_zh_raw: str) -> str:
    if cred_zh_raw:
        return cred_zh_raw
    perfs = card.get("performers") or []
    if kind not in ("ending", "curtain_call") or not perfs:
        return ""
    entries: list[str] = []
    for p in perfs:
        if not isinstance(p, dict):
            continue
        role = str(p.get("character_zh") or p.get("role") or p.get("character") or "").split(" (")[0].strip()
        cast = str(p.get("cv_zh") or p.get("cast_zh") or p.get("cast") or p.get("cv") or "").strip()
        if role and cast:
            entries.append(f"{role}（{cast}）")
        elif role or cast:
            entries.append(role or cast)
    if not entries:
        return ""
    if len(entries) >= 5:
        return f"{' / '.join(entries[:3])}\n{' / '.join(entries[3:])}"
    return " / ".join(entries)


def _build_eq_bars_p1(x0: int, cy: int, heights: list[int], bar_w: int = 4, gap: int = 3) -> tuple[str, str]:
    ev, od = [], []
    for i, h in enumerate(heights):
        x, y1 = x0 + i * (bar_w + gap), cy - h // 2
        rect = f"m {x} {y1} l {x + bar_w} {y1} l {x + bar_w} {y1 + h} l {x} {y1 + h}"
        (ev if i % 2 == 0 else od).append(rect)
    return " ".join(ev), " ".join(od)


@register_title_card("baroque_opera")
def _card_baroque_opera(
    resolved: list[tuple[int, int, int, int, dict[str, Any]]],
    theme: dict[str, Any],
    freg: FontRegistry,
) -> tuple[list[AssEvent], list[dict[str, Any]]]:
    jp_fam, jp_ttf, jp_b = freg.role_font("jp")
    zh_fam, zh_ttf, zh_b = freg.role_font("zh")
    en_fam, en_ttf, en_b = freg.role_font("en")
    evs: list[AssEvent] = []
    summary: list[dict[str, Any]] = []
    outer_d = normalize_p_zero("m 104 0 l 208 104 l 104 208 l 0 104 m 104 20 l 20 104 l 104 188 l 188 104")
    inner_d = normalize_p_zero("m 44 0 l 88 44 l 44 88 l 0 44")

    for s_cs, e_cs, fi, fo, card in resolved:
        kind = card["_kind"]
        cid = sanitize_ass_field(str(card.get("id") or card.get("track") or kind))
        title_jp_raw = str(card.get("title_jp") or card.get("title_ja") or card.get("title") or "").strip()
        sub_zh_raw = str(card.get("display_line_zh") or card.get("title_zh") or card.get("subtitle_zh") or "").strip()
        cred_zh_raw = str(card.get("credits_line_zh") or card.get("credits_zh") or card.get("venue_zh") or card.get("credits") or "").strip()
        track_raw = str(card.get("track") or card.get("song_no") or card.get("track_label") or "").strip()

        tjp_esc = escape_ass_text(title_jp_raw)
        dzh_esc = escape_ass_text(sub_zh_raw)
        trk_esc = escape_ass_text(track_raw)
        sub_raw = ""
        sub_is_jp = False
        cred_raw = ""

        if kind == "opening":
            mpw = f"{title_jp_raw}  |  {sub_zh_raw}" if sub_zh_raw else title_jp_raw
            if has_cjk(title_jp_raw):
                tjp_safe = freg.cmap_safe_span(tjp_esc, jp_ttf, f"\\fn{jp_fam}{jp_b}\\fs40\\fsp1.6")
                tpart = f"{{\\fn{jp_fam}{jp_b}\\fs40\\fsp1.6\\c&HF8F4FA&}}{tjp_safe}"
            else:
                tjp_safe = freg.cmap_safe_span(tjp_esc, en_ttf, f"\\fn{en_fam}{en_b}\\fs40\\fsp1.4")
                tpart = f"{{\\fn{en_fam}{en_b}\\fs40\\fsp1.4\\c&HF8F4FA&}}{tjp_safe}"
            dzh_safe = freg.cmap_safe_span(dzh_esc, zh_ttf, f"\\fn{zh_fam}{zh_b}\\fs29\\fsp2.0") if dzh_esc else ""
            mtxt = (
                f"{tpart}{{\\fn{en_fam}\\b0\\fs26\\c&H7AA6C2&}}  |  {{\\fn{zh_fam}{zh_b}\\fs29\\fsp2.0\\c&H94CAE6&}}{dzh_safe}"
                if dzh_safe else tpart
            )
            sub_jp_val = str(card.get("subtitle_jp") or "").strip()
            if sub_jp_val:
                sub_raw, sub_is_jp = sub_jp_val, True
            else:
                sub_raw, sub_is_jp = str(card.get("subtitle_zh") or "").strip(), False
            cred_raw = str(card.get("venue_zh") or cred_zh_raw).strip()
        elif kind == "solo":
            mpw = f"SOLO  |  {title_jp_raw}"
            sjp = freg.cmap_safe_span(tjp_esc, en_ttf, f"\\fn{en_fam}{en_b}\\fs40\\fsp1.2")
            mtxt = f"{{\\fn{en_fam}{en_b}\\fs28\\fsp2.4\\c&H94CAE6&}}SOLO{{\\fn{en_fam}\\b0\\fs26\\c&H7AA6C2&}}  |  {{\\fn{en_fam}{en_b}\\fs40\\fsp1.2\\c&HF8F4FA&}}{sjp}"
            sub_raw = sub_zh_raw
            cred_raw = cred_zh_raw
        elif kind in ("ending", "curtain_call"):
            mpw = f"Curtain Call  |  {sub_zh_raw}" if sub_zh_raw else "Curtain Call"
            dzh_safe = freg.cmap_safe_span(dzh_esc, zh_ttf, f"\\fn{zh_fam}{zh_b}\\fs29\\fsp2.0") if dzh_esc else ""
            mtxt = (
                f"{{\\fn{en_fam}{en_b}\\fs40\\fsp1.4\\c&HF8F4FA&}}Curtain Call{{\\fn{en_fam}\\b0\\fs26\\c&H7AA6C2&}}  |  {{\\fn{zh_fam}{zh_b}\\fs29\\fsp2.0\\c&H94CAE6&}}{dzh_safe}"
                if dzh_safe else f"{{\\fn{en_fam}{en_b}\\fs40\\fsp1.4\\c&HF8F4FA&}}Curtain Call"
            )
            sub_raw = str(card.get("subtitle_zh") or "").strip()
            cred_raw = _format_performers_credits(card, kind, cred_zh_raw)
        else:
            mpw = f"{track_raw}  |  {title_jp_raw}" if track_raw else title_jp_raw
            trk_safe = freg.cmap_safe_span(trk_esc, en_ttf, f"\\fn{en_fam}{en_b}\\fs29\\fsp2.5") if trk_esc else ""
            if has_cjk(title_jp_raw):
                sjp = freg.cmap_safe_span(tjp_esc, jp_ttf, f"\\fn{jp_fam}{jp_b}\\fs40\\fsp2.0")
                tpart = f"{{\\fn{jp_fam}{jp_b}\\fs40\\fsp2.0\\c&HF8F4FA&}}{sjp}"
            else:
                sjp = freg.cmap_safe_span(tjp_esc, en_ttf, f"\\fn{en_fam}{en_b}\\fs40\\fsp1.2")
                tpart = f"{{\\fn{en_fam}{en_b}\\fs40\\fsp1.2\\c&HF8F4FA&}}{sjp}"
            mtxt = (
                f"{{\\fn{en_fam}{en_b}\\fs29\\fsp2.5\\c&H94CAE6&}}{trk_safe}{{\\fn{en_fam}\\b0\\fs26\\c&H7AA6C2&}}  |  {tpart}"
                if trk_safe else tpart
            )
            sub_raw = sub_zh_raw
            cred_raw = cred_zh_raw

        # Measure RAW pre-tag strings BEFORE cmap_safe_span!
        sfs = 26 if kind == "opening" else 28
        mw = est_text_px(mpw, 40, 1.4) + 70
        sw = (est_text_px(sub_raw.replace("\n", r"\N"), sfs, 2.0) + 60) if sub_raw else 0.0
        cw = (est_text_px(cred_raw.replace("\n", r"\N"), 21, 0.8) + 60) if cred_raw else 0.0

        if sub_raw:
            sub_in = escape_ass_text(sub_raw)
            if sub_is_jp:
                sub_txt = freg.cmap_safe_span(sub_in, jp_ttf, f"\\fn{jp_fam}{jp_b}\\i1\\fs{sfs}")
                sub_style = "Title_Sub_JP"
            else:
                sub_txt = freg.cmap_safe_span(sub_in, zh_ttf, f"\\fn{zh_fam}{zh_b}\\i1\\fs{sfs}")
                sub_style = "Title_Sub"
        else:
            sub_txt, sub_style = "", "Title_Sub"

        if cred_raw:
            cred_in = escape_ass_text(cred_raw)
            cred_txt = freg.cmap_safe_span(cred_in, zh_ttf, f"\\fn{zh_fam}{zh_b}\\i0\\fs21")
            cred_lines = cred_in.count(r"\N") + 1
        else:
            cred_txt, cred_lines = "", 0

        pw = int(max(560, min(1160, max(mw, sw, cw) + 84)))
        ph = (196 if cred_lines >= 2 else 166) if (sub_txt and cred_txt) else (136 if (sub_txt or cred_txt) else 104)
        px0, py0 = 40, 35
        px1, py1 = px0 + pw, py0 + ph
        evs.append(AssEvent(0, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi + 40},{fo + 20})\\1c&H130618&\\1a&H44&\\bord0\\blur22\\shad0\\p1}}m {px0} {py0} l {px1} {py0} l {px1 - 48} {py1} l {px0} {py1}", 1))
        evs.append(AssEvent(1, s_cs, e_cs, "FX_Draw", cid, f"{{\\an5\\pos(86,78)\\fad({fi},{fo})\\1c&H381CD0&\\1a&H44&\\bord4\\3c&H381CD0&\\3a&H64&\\blur5\\shad0\\p4}}{inner_d}", 2))
        evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an5\\pos(86,78)\\fad({fi},{fo})\\1c&H8EC4E0&\\bord0.7\\3c&H16081C&\\blur0.4\\shad0\\p4}}{outer_d}", 3))
        evs.append(AssEvent(3, s_cs, e_cs, "FX_Draw", cid, f"{{\\an5\\pos(86,78)\\fad({fi},{fo})\\1c&H4220DC&\\bord0.7\\3c&H96CBE6&\\blur0.3\\shad0\\p4}}{inner_d}", 4))
        rlen = int(max(420, min(920, pw - 110)))
        evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an4\\pos(86,107)\\fad(180,{fo})\\clip(82,97,82,117)\\t(100,550,0.65,\\clip(82,97,{86 + rlen + 20},117))\\1c&H90C6E2&\\1a&H0C&\\bord0.5\\3c&H18081C&\\3a&H58&\\blur0.4\\shad0\\p4}}m 0 0 l {rlen * 8} 7 l 0 14", 5))
        evs.append(AssEvent(1, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos(114,53)\\fad({fi},{fo})\\1a&HFF&\\3c&H4216A0&\\3a&H6E&\\bord4.5\\blur7\\shad0}}{mtxt}", 6))
        evs.append(AssEvent(3, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos(114,53)\\fad({fi},{fo})\\blur0.5}}{mtxt}", 7))
        cred_y = 119
        if sub_txt:
            fs_tag = "\\fs26\\fsp1.6" if kind == "opening" else ""
            evs.append(AssEvent(3, _delayed_start(s_cs, e_cs, 14), e_cs, sub_style, cid, f"{{\\an7\\pos(114,116)\\fad({fi},{max(300, fo - 20)}){fs_tag}\\blur0.5}}{sub_txt}", 8))
            cred_y = 156
        if cred_txt:
            evs.append(AssEvent(3, _delayed_start(s_cs, e_cs, 22), e_cs, "Title_Credits", cid, f"{{\\an7\\pos(114,{cred_y})\\fad({fi},{max(300, fo - 20)})\\blur0.4}}{cred_txt}", 9))
        summary.append({"id": cid, "kind": kind, "start": cs_to_ass_time(s_cs), "end": cs_to_ass_time(e_cs), "title_jp": title_jp_raw})
    return evs, summary


@register_title_card("cyber_hud")
def _card_cyber_hud(
    resolved: list[tuple[int, int, int, int, dict[str, Any]]],
    theme: dict[str, Any],
    freg: FontRegistry,
) -> tuple[list[AssEvent], list[dict[str, Any]]]:
    jp_fam, jp_ttf, jp_b = freg.role_font("jp")
    zh_fam, zh_ttf, zh_b = freg.role_font("zh")
    en_fam, en_ttf, en_b = freg.role_font("en")
    mono_fam, mono_ttf, mono_b = freg.role_font("mono")
    pal = theme["palette"]
    evs: list[AssEvent] = []
    summary: list[dict[str, Any]] = []

    for s_cs, e_cs, fi, fo, card in resolved:
        kind = card["_kind"]
        cid = sanitize_ass_field(str(card.get("id") or card.get("track") or kind))
        title_jp_raw = str(card.get("title_jp") or card.get("title_ja") or card.get("title") or "").strip()
        sub_zh_raw = str(card.get("display_line_zh") or card.get("title_zh") or card.get("subtitle_zh") or "").strip()
        cred_zh_raw = str(card.get("credits_line_zh") or card.get("credits_zh") or card.get("venue_zh") or card.get("credits") or "").strip()
        track_raw = str(card.get("track") or card.get("song_no") or card.get("track_label") or "").strip()

        acc_m, acc_s = pal["accent_main"], pal["accent_sub"]
        telem = str(card.get("telemetry") or pal["telemetry_default"])
        sub_is_jp = False
        if kind == "opening":
            prefix = track_raw or "LIVE"
            mraw = title_jp_raw or f"{theme.get('display_name', 'LIVE')} LIVE"
            if not sub_zh_raw:
                sub_jp = str(card.get("subtitle_jp") or "").strip()
                if sub_jp:
                    sub_zh_raw = sub_jp
                    sub_is_jp = True
            telem = str(card.get("telemetry") or pal["telemetry_opening"])
        elif kind in ("interlude", "remix", "vtr", "se"):
            prefix, mraw = track_raw or "INTERLUDE", title_jp_raw or "SOUNDWAVE INTERLUDE"
            acc_m, acc_s = acc_s, acc_m
            telem = str(card.get("telemetry") or pal["telemetry_interlude"])
        elif kind == "solo":
            prefix, mraw = track_raw or "SOLO", title_jp_raw or "INSTRUMENTAL SOLO RELAY"
            _, _, _, mcol, _ = resolve_member(title_jp_raw, theme)
            if mcol != acc_m:
                acc_m, acc_s = mcol, pal["accent_main"]
            telem = str(card.get("telemetry") or pal["telemetry_solo"])
        elif kind in ("ending", "curtain_call"):
            prefix, mraw = track_raw or "FINALE", title_jp_raw or "Curtain Call"
            telem = str(card.get("telemetry") or pal["telemetry_ending"])
        else:
            prefix, mraw = track_raw or "LIVE", title_jp_raw
            if prefix.upper().startswith("EN") and not card.get("telemetry"):
                telem = pal["telemetry_encore"]

        mttf = jp_ttf if has_cjk(mraw) else en_ttf
        mfsp = 1.4 if has_cjk(mraw) else 1.0
        mfs = 34 if freg.measure_ttf_px(mraw, mttf, 40, mfsp) > 840 else 40
        pfs = 22 if len(prefix) > 8 else (25 if len(prefix) > 5 else 28)
        pfsp = 1.4 if len(prefix) > 8 else 2.0
        pesc = freg.cmap_safe_span(escape_ass_text(prefix), en_ttf, f"\\fn{en_fam}{en_b}\\fs{pfs}\\fsp{pfsp}")
        if has_cjk(mraw):
            tesc = freg.cmap_safe_span(escape_ass_text(mraw), jp_ttf, f"\\fn{jp_fam}{jp_b}\\fs{mfs}\\fsp1.4")
            tstyled = f"{{\\fn{jp_fam}{jp_b}\\fs{mfs}\\fsp1.4\\c&HFFFFFF&}}{tesc}"
        else:
            tesc = freg.cmap_safe_span(escape_ass_text(mraw), en_ttf, f"\\fn{en_fam}{en_b}\\fs{mfs}\\fsp1.0")
            tstyled = f"{{\\fn{en_fam}{en_b}\\fs{mfs}\\fsp1.0\\c&HFFFFFF&}}{tesc}"

        pref_x = 134
        slash_x = int(round(pref_x + freg.measure_ttf_px(prefix, en_ttf, pfs, pfsp) + 16))
        title_x = slash_x + 30
        if sub_zh_raw:
            if sub_is_jp:
                sub_esc = freg.cmap_safe_span(escape_ass_text(sub_zh_raw), jp_ttf, f"\\fn{jp_fam}{jp_b}")
                sub_style, sub_ttf = "Title_Sub_JP", jp_ttf
            else:
                sub_esc = freg.cmap_safe_span(escape_ass_text(sub_zh_raw), zh_ttf, f"\\fn{zh_fam}{zh_b}")
                sub_style, sub_ttf = "Title_Sub", zh_ttf
        else:
            sub_esc, sub_style, sub_ttf = "", "Title_Sub", zh_ttf

        cred_zh_raw = _format_performers_credits(card, kind, cred_zh_raw)
        cred_esc = freg.cmap_safe_span(escape_ass_text(cred_zh_raw), zh_ttf, f"\\fn{zh_fam}{zh_b}") if cred_zh_raw else ""
        cred_lines = (cred_esc.count(r"\N") + 1) if cred_esc else 0
        meta_esc = freg.cmap_safe_span(escape_ass_text(telem), mono_ttf, f"\\fn{mono_fam}{mono_b}\\fs15\\fsp1.4")
        meta_w = freg.measure_ttf_px(telem, mono_ttf, 15, 1.4)

        mend = title_x + freg.measure_ttf_px(mraw, mttf, mfs, mfsp)
        send = (pref_x + freg.measure_ttf_px(sub_zh_raw, sub_ttf, 27, 2.4)) if sub_esc else 0
        cend = (pref_x + freg.measure_ttf_px(cred_zh_raw.replace("\n", r"\N"), zh_ttf, 19, 0.6)) if cred_esc else 0
        px1 = int(min(1540, max(mend + meta_w + 64, send + 76, cend + 76, 868)))
        py0 = 36
        ph = (196 if cred_lines >= 2 else 170) if (sub_esc and cred_esc) else (136 if (sub_esc or cred_esc) else 100)
        py1 = py0 + ph

        plate = f"m 66 {py0} l {px1} {py0} l {px1 - 26} {py1 - 22} l {px1 - 48} {py1} l 36 {py1} l 50 {py0 + 20}"
        evs.append(AssEvent(0, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi + 30},{fo})\\1c&H08040A&\\1a&H44&\\bord0\\blur18\\shad0\\p1}}{plate}", 1))
        evs.append(AssEvent(0, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c&H180A12&\\1a&H22&\\bord1.3\\3c&H785E08&\\3a&H46&\\blur0.4\\shad0\\p1}}{plate}", 2))

        sy = py1 - max(26, int(ph * 0.22))
        dxs, dxg = int(round(18 * (sy - py0) / ph)), int(round(18 * (sy + 8 - py0) / ph))
        bc = f"m 62 {py0} l 70 {py0} l {70 - dxs} {sy} l {62 - dxs} {sy}"
        bm = f"m {62 - dxg} {sy + 8} l {70 - dxg} {sy + 8} l 46 {py1} l 38 {py1}"
        evs.append(AssEvent(1, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c{acc_m}\\1a&H42&\\bord3.5\\3c{acc_m}\\3a&H58&\\blur6.0\\shad0\\p1}}{bc}", 3))
        evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c{acc_m}\\bord0\\blur0.2\\shad0\\p1}}{bc}", 4))
        evs.append(AssEvent(1, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c{acc_s}\\1a&H42&\\bord3.2\\3c{acc_s}\\3a&H58&\\blur5.5\\shad0\\p1}}{bm}", 5))
        evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c{acc_s}\\bord0\\blur0.2\\shad0\\p1}}{bm}", 6))

        tr = f"m 70 {py0} l 266 {py0} l 262 {py0 + 4} l 69 {py0 + 4}"
        br = f"m {px1 - 152} {py1 - 4} l {px1 - 50} {py1 - 4} l {px1 - 30} {py1 - 24} l {px1 - 22} {py1 - 66} l {px1 - 18} {py1 - 66} l {px1 - 26} {py1 - 22} l {px1 - 48} {py1} l {px1 - 156} {py1}"
        evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c{acc_m}\\bord0\\blur0.2\\shad0\\p1}}{tr}", 7))
        evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c{acc_s}\\bord0\\blur0.2\\shad0\\p1}}{br}", 8))

        eqc, eqm = _build_eq_bars_p1(76, 77, [16, 32, 44, 24, 38, 18, 28])
        evs.append(AssEvent(1, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c{acc_m}\\1a&H4A&\\bord2.8\\3c{acc_m}\\3a&H60&\\blur5.0\\shad0\\p1}}{eqc}", 9))
        evs.append(AssEvent(1, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c{acc_s}\\1a&H4A&\\bord2.8\\3c{acc_s}\\3a&H60&\\blur5.0\\shad0\\p1}}{eqm}", 10))
        evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c{acc_m}\\bord0\\blur0.2\\shad0\\p1}}{eqc}", 11))
        evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c{acc_s}\\bord0\\blur0.2\\shad0\\p1}}{eqm}", 12))

        if sub_esc or cred_esc:
            rx1 = px1 - 50
            sp = min(310, rx1 - 60)
            rc = f"m 134 111 l {sp} 111 l {sp + 6} 105 l {sp + 12} 117 l {sp + 18} 108 l {sp + 24} 114 l {sp + 30} 111 l {rx1} 111 l {rx1 - 12} 114 l {sp + 30} 114 l {sp + 24} 117 l {sp + 18} 111 l {sp + 12} 120 l {sp + 6} 108 l {sp} 114 l 134 114"
            rm = f"m {sp + 5} 104 l {sp + 9} 104 l {sp + 14} 119 l {sp + 10} 119"
            cw_clip = f"\\clip(130,98,130,126)\\t(80,460,0.6,\\clip(130,98,{rx1 + 12},126))"
            evs.append(AssEvent(1, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad(200,{fo}){cw_clip}\\1c{acc_m}\\1a&H50&\\bord2.2\\3c{acc_m}\\3a&H68&\\blur4.0\\shad0\\p1}}{rc}", 13))
            evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad(200,{fo}){cw_clip}\\1c{acc_m}\\1a&H0A&\\bord0\\blur0.2\\shad0\\p1}}{rc}", 14))
            evs.append(AssEvent(3, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad(200,{fo}){cw_clip}\\1c{acc_s}\\bord0\\blur0.2\\shad0\\p1}}{rm}", 15))

        evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos({slash_x},57)\\fad({fi},{fo})\\1c{acc_s}\\bord0\\blur0.2\\shad0\\p1}}m 12 0 l 19 0 l 7 36 l 0 36", 16))
        py_p = 62 if pfs <= 22 else (60 if pfs <= 25 else 58)
        evs.append(AssEvent(1, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos({pref_x},{py_p})\\fad({fi},{fo})\\fn{en_fam}{en_b}\\fs{pfs}\\fsp{pfsp}\\1a&HFF&\\3c{acc_m}\\3a&H50&\\bord4.8\\blur7.5\\shad0}}{pesc}", 17))
        evs.append(AssEvent(3, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos({pref_x},{py_p})\\fad({fi},{fo})\\fn{en_fam}{en_b}\\fs{pfs}\\fsp{pfsp}\\c{acc_m}\\blur0.3}}{pesc}", 18))
        ty = 50 if mfs == 40 else 54
        evs.append(AssEvent(1, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos({title_x},{ty})\\fad({fi},{fo})\\1a&HFF&\\3c{acc_m}\\3a&H54&\\bord5.6\\blur8.5\\shad0}}{tstyled}", 19))
        evs.append(AssEvent(2, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos({title_x},{ty})\\fad({fi},{fo})\\1a&HFF&\\3c{acc_s}\\3a&H68&\\bord3.0\\blur4.0\\shad0}}{tstyled}", 20))
        evs.append(AssEvent(3, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos({title_x},{ty})\\fad({fi},{fo})\\blur0.3}}{tstyled}", 21))
        evs.append(AssEvent(3, s_cs, e_cs, "Tech_Meta", cid, f"{{\\an9\\pos({px1 - 20},46)\\fad({fi},{fo})\\c{acc_m}\\1a&H28&\\blur0.2}}{meta_esc}", 22))
        cred_y = 124
        if sub_esc:
            evs.append(AssEvent(3, _delayed_start(s_cs, e_cs, 12), e_cs, sub_style, cid, f"{{\\an7\\pos({pref_x},124)\\fad({fi},{fo})\\blur0.3}}{sub_esc}", 23))
            cred_y = 162
        if cred_esc:
            evs.append(AssEvent(3, _delayed_start(s_cs, e_cs, 20), e_cs, "Title_Credits", cid, f"{{\\an7\\pos({pref_x},{cred_y})\\fad({fi},{fo})\\blur0.2}}{cred_esc}", 24))
        summary.append({"id": cid, "kind": kind, "start": cs_to_ass_time(s_cs), "end": cs_to_ass_time(e_cs), "title": mraw})
    return evs, summary


@register_title_card("seam_poetry")
def _card_seam_poetry(
    resolved: list[tuple[int, int, int, int, dict[str, Any]]],
    theme: dict[str, Any],
    freg: FontRegistry,
) -> tuple[list[AssEvent], list[dict[str, Any]]]:
    jp_fam, jp_ttf, jp_b = freg.role_font("jp")
    zh_fam, zh_ttf, zh_b = freg.role_font("zh")
    en_fam, en_ttf, en_b = freg.role_font("en")
    evs: list[AssEvent] = []
    summary: list[dict[str, Any]] = []
    star4 = normalize_p_zero("m 88 0 l 108 68 l 176 88 l 108 108 l 88 176 l 68 108 l 0 88 l 68 68")

    for s_cs, e_cs, fi, fo, card in resolved:
        kind = card["_kind"]
        cid = sanitize_ass_field(str(card.get("id") or card.get("track") or kind))
        title_jp_raw = str(card.get("title_jp") or card.get("title_ja") or card.get("title") or "").strip()
        sub_zh_raw = str(card.get("display_line_zh") or card.get("title_zh") or card.get("subtitle_zh") or "").strip()
        cred_zh_raw = str(card.get("credits_line_zh") or card.get("credits_zh") or card.get("venue_zh") or card.get("credits") or "").strip()
        track_raw = str(card.get("track") or card.get("song_no") or card.get("track_label") or "").strip()
        if not track_raw:
            track_raw = {"opening": "LIVE", "ending": "FINALE", "curtain_call": "FINALE", "interlude": "VTR", "vtr": "VTR"}.get(kind, "SONG")
        reading_raw = str(card.get("reading") or card.get("reading_ja") or "").strip()
        cred_zh_raw = _format_performers_credits(card, kind, cred_zh_raw)
        sr_flag = card.get("show_reading")
        show_reading = reading_raw if (kind == "song" and reading_raw and (sr_flag is True or (sr_flag is None and reading_raw.replace(" ", "") != title_jp_raw.replace(" ", "")))) else ""

        jp_w40 = freg.measure_ttf_px(title_jp_raw, jp_ttf, 40, 2.0)
        jp_fs = 31 if jp_w40 > 840 else (35 if jp_w40 > 660 else 40)
        tr_fs = 20 if len(track_raw) > 8 else (24 if len(track_raw) > 5 else 28)
        tr_fsp = 1.2 if len(track_raw) > 8 else (1.6 if len(track_raw) > 5 else 2.2)

        tr_esc = freg.cmap_safe_span(escape_ass_text(track_raw), en_ttf, f"\\fn{en_fam}{en_b}\\fs{tr_fs}\\fsp{tr_fsp}")
        jp_esc = freg.cmap_safe_span(escape_ass_text(title_jp_raw), jp_ttf, f"\\fn{jp_fam}{jp_b}\\fs{jp_fs}\\fsp2.0")
        read_esc = freg.cmap_safe_span(escape_ass_text(show_reading), jp_ttf, f"\\fn{jp_fam}{jp_b}\\fs22\\fsp1.8") if show_reading else ""
        sub_esc = freg.cmap_safe_span(escape_ass_text(sub_zh_raw), zh_ttf, f"\\fn{zh_fam}{zh_b}\\i1\\fs27\\fsp2.2") if sub_zh_raw else ""
        cred_esc = freg.cmap_safe_span(escape_ass_text(cred_zh_raw), zh_ttf, f"\\fn{zh_fam}{zh_b}\\fs20\\fsp0.8") if cred_zh_raw else ""
        cred_lines = (cred_esc.count(r"\N") + 1) if cred_esc else 0

        tr_w = freg.measure_ttf_px(track_raw, en_ttf, tr_fs, tr_fsp)
        jp_w = freg.measure_ttf_px(title_jp_raw, jp_ttf, jp_fs, 2.0)
        read_w = (freg.measure_ttf_px(show_reading, jp_ttf, 22, 1.8) + 28) if read_esc else 0.0
        sub_w = freg.measure_ttf_px(sub_zh_raw, zh_ttf, 27, 2.2) if sub_esc else 0.0
        cred_w = freg.measure_ttf_px(cred_zh_raw.replace("\n", r"\N"), zh_ttf, 20, 0.8) if cred_esc else 0.0

        px0, py0, tx_track = 44, 38, 114
        tx_bar = int(round(tx_track + tr_w + 18))
        tx_title = tx_bar + 20
        tx_read = int(round(tx_title + jp_w + 22))
        pw = int(max(620, min(1320, max(tx_title + jp_w + read_w, tx_track + sub_w, tx_track + cred_w) + 66 - px0)))
        ph = (192 if cred_lines >= 2 else 162) if (sub_esc and cred_esc) else (132 if (sub_esc or cred_esc) else 98)
        px1, py1 = px0 + pw, py0 + ph

        evs.append(AssEvent(0, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi + 20},{fo + 20})\\1c&H2A1A0C&\\1a&H34&\\bord0\\blur20\\shad0\\p1}}m {px0} {py0} l {px1} {py0} l {px1 - 42} {py1} l {px0} {py1}", 1))
        n_st = max(3, min(6, (ph - 24) // 28))
        st_step = max(24, (ph - 36) // max(1, n_st - 1)) if n_st > 1 else 28
        vst = " ".join(f"m 55 {py0 + 16 + i * st_step} l 61 {py0 + 16 + i * st_step} l 61 {py0 + 28 + i * st_step} l 55 {py0 + 28 + i * st_step}" for i in range(n_st))
        evs.append(AssEvent(1, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c&HBB8833&\\1a&H34&\\bord0\\blur0.4\\shad0\\p1}}m 57 {py0 + 8} l 59 {py0 + 8} l 59 {py1 - 8} l 57 {py1 - 8}", 2))
        evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c&HDDBB77&\\bord0.8\\3c&HBB8833&\\3a&H58&\\blur1.2\\shad0\\p1}}{vst}", 3))
        evs.append(AssEvent(1, s_cs, e_cs, "FX_Draw", cid, f"{{\\an5\\pos(86,78)\\fad({fi},{fo})\\1c&HBB8833&\\1a&H34&\\bord3.8\\3c&HBB8833&\\3a&H54&\\blur5.5\\shad0\\p4}}{star4}", 4))
        evs.append(AssEvent(3, s_cs, e_cs, "FX_Draw", cid, f"{{\\an5\\pos(86,78)\\fad({fi},{fo})\\1c&HF6ECDE&\\bord0.6\\3c&H2A1A0C&\\blur0.2\\shad0\\p4}}{star4}", 5))
        evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c&HDDBB77&\\1a&H28&\\bord0\\blur0.2\\shad0\\p1}}m {tx_bar} 60 l {tx_bar + 2} 60 l {tx_bar + 2} 96 l {tx_bar} 96", 6))

        if sub_esc or cred_esc:
            rlen = int(max(380, min(1080, pw - 110)))
            rst = " ".join(f"m {dx * 8} 0 l {dx * 8 + 20} 0 l {dx * 8 + 10} 32 l {dx * 8 - 10} 32" for dx in (32, 54, 76))
            rclip = f"\\clip(82,98,82,120)\\t(100,520,0.65,\\clip(82,98,{86 + rlen + 20},120))"
            evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(86,108)\\fad(200,{fo}){rclip}\\1c&HDDBB77&\\1a&H08&\\bord0.4\\3c&H24160A&\\blur0.3\\shad0\\p4}}m 0 0 l {rlen * 8} 7 l 0 14", 7))
            evs.append(AssEvent(3, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(86,107)\\fad(200,{fo}){rclip}\\1c&HFEFAF6&\\1a&H0A&\\bord0\\blur0.2\\shad0\\p4}}{rst}", 8))

        tr_y = 68 if tr_fs <= 20 else (66 if tr_fs <= 24 else 64)
        jp_y = 54 if jp_fs == 40 else (57 if jp_fs >= 35 else 60)
        evs.append(AssEvent(1, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos({tx_track},{tr_y})\\fad({fi},{fo})\\fn{en_fam}{en_b}\\fs{tr_fs}\\fsp{tr_fsp}\\1a&HFF&\\3c&HBB8833&\\3a&H4A&\\bord4.6\\blur7.0\\shad0}}{tr_esc}", 9))
        evs.append(AssEvent(3, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos({tx_track},{tr_y})\\fad({fi},{fo})\\fn{en_fam}{en_b}\\fs{tr_fs}\\fsp{tr_fsp}\\c&HDDBB77&\\blur0.3}}{tr_esc}", 10))
        evs.append(AssEvent(1, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos({tx_title},{jp_y})\\fad({fi},{fo})\\fs{jp_fs}\\1a&HFF&\\3c&HBB8833&\\3a&H48&\\bord5.2\\blur8.0\\shad0}}{jp_esc}", 11))
        evs.append(AssEvent(3, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos({tx_title},{jp_y})\\fad({fi},{fo})\\fs{jp_fs}\\blur0.4}}{jp_esc}", 12))
        if read_esc:
            evs.append(AssEvent(3, s_cs, e_cs, "Title_Reading", cid, f"{{\\an7\\pos({tx_read},68)\\fad({fi},{fo})\\blur0.3}}·  {read_esc}", 12))
        cred_y = 120
        if sub_esc:
            evs.append(AssEvent(3, _delayed_start(s_cs, e_cs, 14), e_cs, "Title_Sub", cid, f"{{\\an7\\pos({tx_track},118)\\fad({fi},{max(280, fo - 20)})\\blur0.4}}{sub_esc}", 13))
            cred_y = 156
        if cred_esc:
            evs.append(AssEvent(3, _delayed_start(s_cs, e_cs, 22), e_cs, "Title_Credits", cid, f"{{\\an7\\pos({tx_track},{cred_y})\\fad({fi},{max(280, fo - 20)})\\blur0.3}}{cred_esc}", 14))
        summary.append({"id": cid, "kind": kind, "start": cs_to_ass_time(s_cs), "end": cs_to_ass_time(e_cs), "title_jp": title_jp_raw})
    return evs, summary


@register_title_card("rose_opera")
def _card_rose_opera(
    resolved: list[tuple[int, int, int, int, dict[str, Any]]],
    theme: dict[str, Any],
    freg: FontRegistry,
) -> tuple[list[AssEvent], list[dict[str, Any]]]:
    jp_fam, jp_ttf, jp_b = freg.role_font("jp")
    zh_fam, zh_ttf, zh_b = freg.role_font("zh")
    en_fam, en_ttf, en_b = freg.role_font("en")
    evs: list[AssEvent] = []
    summary: list[dict[str, Any]] = []
    rose_o = normalize_p_zero("m 104 0 l 134 74 l 208 104 l 134 134 l 104 208 l 74 134 l 0 104 l 74 74")
    rose_i = normalize_p_zero("m 44 0 l 88 44 l 44 88 l 0 44")

    for s_cs, e_cs, fi, fo, card in resolved:
        kind = card["_kind"]
        cid = sanitize_ass_field(str(card.get("id") or card.get("track") or kind))
        title_jp_raw = str(card.get("title_jp") or card.get("title_ja") or card.get("title") or "").strip()
        sub_zh_raw = str(card.get("display_line_zh") or card.get("title_zh") or card.get("subtitle_zh") or "").strip()
        cred_zh_raw = str(card.get("credits_line_zh") or card.get("credits_zh") or card.get("venue_zh") or card.get("credits") or "").strip()
        track_raw = str(card.get("track") or card.get("song_no") or card.get("track_label") or "").strip()
        if not track_raw:
            track_raw = {"opening": "LIVE", "ending": "FINALE", "curtain_call": "FINALE", "solo": "SOLO"}.get(kind, "SONG")

        cred_zh_raw = _format_performers_credits(card, kind, cred_zh_raw)
        mttf = jp_ttf if has_cjk(title_jp_raw) else en_ttf
        mfam, mb = (jp_fam, jp_b) if has_cjk(title_jp_raw) else (en_fam, en_b)
        mfs = 34 if freg.measure_ttf_px(title_jp_raw, mttf, 40, 1.8) > 840 else 40
        tr_esc = freg.cmap_safe_span(escape_ass_text(track_raw), en_ttf, f"\\fn{en_fam}{en_b}\\fs28\\fsp2.2")
        t_esc = freg.cmap_safe_span(escape_ass_text(title_jp_raw), mttf, f"\\fn{mfam}{mb}\\fs{mfs}\\fsp1.6")
        sub_esc = freg.cmap_safe_span(escape_ass_text(sub_zh_raw), zh_ttf, f"\\fn{zh_fam}{zh_b}\\i1\\fs28\\fsp2.2") if sub_zh_raw else ""
        cred_esc = freg.cmap_safe_span(escape_ass_text(cred_zh_raw), zh_ttf, f"\\fn{zh_fam}{zh_b}\\fs20\\fsp0.8") if cred_zh_raw else ""
        cred_lines = (cred_esc.count(r"\N") + 1) if cred_esc else 0

        tr_w = freg.measure_ttf_px(track_raw, en_ttf, 28, 2.2)
        t_w = freg.measure_ttf_px(title_jp_raw, mttf, mfs, 1.6)
        sub_w = freg.measure_ttf_px(sub_zh_raw, zh_ttf, 28, 2.2) if sub_esc else 0.0
        cred_w = freg.measure_ttf_px(cred_zh_raw.replace("\n", r"\N"), zh_ttf, 20, 0.8) if cred_esc else 0.0

        px0, py0, tx = 42, 36, 118
        t_bar = int(round(tx + tr_w + 18))
        t_x = t_bar + 22
        pw = int(max(620, min(1260, max(t_x + t_w, tx + sub_w, tx + cred_w) + 68 - px0)))
        ph = (196 if cred_lines >= 2 else 166) if (sub_esc and cred_esc) else ((156 if cred_lines >= 2 else 132) if (sub_esc or cred_esc) else 98)
        px1, py1 = px0 + pw, py0 + ph

        evs.append(AssEvent(0, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi + 30},{fo + 20})\\1c&H281108&\\1a&H38&\\bord0\\blur22\\shad0\\p1}}m {px0} {py0} l {px1} {py0} l {px1 - 46} {py1} l {px0} {py1}", 1))
        evs.append(AssEvent(1, s_cs, e_cs, "FX_Draw", cid, f"{{\\an5\\pos(86,78)\\fad({fi},{fo})\\1c&HBA581A&\\1a&H34&\\bord4.2\\3c&HBA581A&\\3a&H54&\\blur5.5\\shad0\\p4}}{rose_o}", 2))
        evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an5\\pos(86,78)\\fad({fi},{fo})\\1c&HF2DEC8&\\bord0.7\\3c&H281108&\\blur0.3\\shad0\\p4}}{rose_o}", 3))
        evs.append(AssEvent(3, s_cs, e_cs, "FX_Draw", cid, f"{{\\an5\\pos(86,78)\\fad({fi},{fo})\\1c&HE68A38&\\bord0.6\\3c&HF2DEC8&\\blur0.2\\shad0\\p4}}{rose_i}", 4))
        evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c&HE68A38&\\1a&H20&\\bord0\\blur0.2\\shad0\\p1}}m {t_bar} 58 l {t_bar + 2} 58 l {t_bar + 2} 96 l {t_bar} 96", 5))
        rlen = int(max(420, min(1020, pw - 110)))
        rclip = f"\\clip(82,97,82,119)\\t(100,520,0.65,\\clip(82,97,{86 + rlen + 20},119))"
        evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(86,107)\\fad(180,{fo}){rclip}\\1c&HF2DEC8&\\1a&H0A&\\bord0.5\\3c&H281108&\\blur0.3\\shad0\\p4}}m 0 0 l {rlen * 8} 7 l 0 14", 6))
        evs.append(AssEvent(1, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos({tx},62)\\fad({fi},{fo})\\fn{en_fam}{en_b}\\fs28\\fsp2.2\\1a&HFF&\\3c&HE68A38&\\3a&H46&\\bord4.6\\blur7.0\\shad0}}{tr_esc}", 7))
        evs.append(AssEvent(3, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos({tx},62)\\fad({fi},{fo})\\fn{en_fam}{en_b}\\fs28\\fsp2.2\\c&HF2C892&\\blur0.3}}{tr_esc}", 8))
        evs.append(AssEvent(1, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos({t_x},52)\\fad({fi},{fo})\\fn{mfam}{mb}\\fs{mfs}\\fsp1.6\\1a&HFF&\\3c&HBA581A&\\3a&H44&\\bord5.4\\blur8.2\\shad0}}{t_esc}", 9))
        evs.append(AssEvent(3, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos({t_x},52)\\fad({fi},{fo})\\fn{mfam}{mb}\\fs{mfs}\\fsp1.6\\blur0.4}}{t_esc}", 10))
        cred_y = 118
        if sub_esc:
            evs.append(AssEvent(3, _delayed_start(s_cs, e_cs, 14), e_cs, "Title_Sub", cid, f"{{\\an7\\pos({tx},116)\\fad({fi},{max(280, fo - 20)})\\blur0.4}}{sub_esc}", 11))
            cred_y = 154
        if cred_esc:
            evs.append(AssEvent(3, _delayed_start(s_cs, e_cs, 22), e_cs, "Title_Credits", cid, f"{{\\an7\\pos({tx},{cred_y})\\fad({fi},{max(280, fo - 20)})\\blur0.3}}{cred_esc}", 12))
        summary.append({"id": cid, "kind": kind, "start": cs_to_ass_time(s_cs), "end": cs_to_ass_time(e_cs), "title_jp": title_jp_raw})
    return evs, summary


@register_title_card("punk_thorn")
def _card_punk_thorn(
    resolved: list[tuple[int, int, int, int, dict[str, Any]]],
    theme: dict[str, Any],
    freg: FontRegistry,
) -> tuple[list[AssEvent], list[dict[str, Any]]]:
    jp_fam, jp_ttf, jp_b = freg.role_font("jp")
    zh_fam, zh_ttf, zh_b = freg.role_font("zh")
    en_fam, en_ttf, en_b = freg.role_font("en")
    mono_fam, mono_ttf, mono_b = freg.role_font("mono")
    evs: list[AssEvent] = []
    summary: list[dict[str, Any]] = []

    for s_cs, e_cs, fi, fo, card in resolved:
        kind = card["_kind"]
        cid = sanitize_ass_field(str(card.get("id") or card.get("track") or kind))
        title_jp_raw = str(card.get("title_jp") or card.get("title_ja") or card.get("title") or "").strip()
        sub_zh_raw = str(card.get("display_line_zh") or card.get("title_zh") or card.get("subtitle_zh") or "").strip()
        cred_zh_raw = str(card.get("credits_line_zh") or card.get("credits_zh") or card.get("venue_zh") or card.get("credits") or "").strip()
        track_raw = str(card.get("track") or card.get("song_no") or card.get("track_label") or "").strip()
        if not track_raw:
            track_raw = {"opening": "LIVE", "ending": "FINALE", "curtain_call": "FINALE"}.get(kind, "M01")

        cred_zh_raw = _format_performers_credits(card, kind, cred_zh_raw)
        mttf = jp_ttf if has_cjk(title_jp_raw) else en_ttf
        mfam, mb = (jp_fam, jp_b) if has_cjk(title_jp_raw) else (en_fam, en_b)
        mfs = 34 if freg.measure_ttf_px(title_jp_raw, mttf, 42, 1.4) > 820 else (38 if has_cjk(title_jp_raw) else 42)
        tr_esc = freg.cmap_safe_span(escape_ass_text(track_raw), en_ttf, f"\\fn{en_fam}{en_b}\\fs30\\fsp1.8")
        t_esc = freg.cmap_safe_span(escape_ass_text(title_jp_raw), mttf, f"\\fn{mfam}{mb}\\fs{mfs}\\fsp1.4")
        sub_esc = freg.cmap_safe_span(escape_ass_text(sub_zh_raw), zh_ttf, f"\\fn{zh_fam}{zh_b}") if sub_zh_raw else ""
        cred_esc = freg.cmap_safe_span(escape_ass_text(cred_zh_raw), zh_ttf, f"\\fn{zh_fam}{zh_b}") if cred_zh_raw else ""
        cred_lines = (cred_esc.count(r"\N") + 1) if cred_esc else 0
        telem = str(card.get("telemetry") or theme["palette"]["telemetry_default"])
        meta_esc = freg.cmap_safe_span(escape_ass_text(telem), mono_ttf, f"\\fn{mono_fam}{mono_b}\\fs15\\fsp1.4")

        pref_x = 128
        slash_x = int(round(pref_x + freg.measure_ttf_px(track_raw, en_ttf, 30, 1.8) + 16))
        title_x = slash_x + 28
        meta_w = freg.measure_ttf_px(telem, mono_ttf, 15, 1.4)
        mend = title_x + freg.measure_ttf_px(title_jp_raw, mttf, mfs, 1.4)
        send = (pref_x + freg.measure_ttf_px(sub_zh_raw, zh_ttf, 27, 2.2)) if sub_esc else 0
        cend = (pref_x + freg.measure_ttf_px(cred_zh_raw.replace("\n", r"\N"), zh_ttf, 19, 0.6)) if cred_esc else 0
        px1 = int(min(1520, max(mend + meta_w + 64, send + 76, cend + 76, 860)))
        py0 = 36
        ph = (198 if cred_lines >= 2 else 168) if (sub_esc and cred_esc) else ((158 if cred_lines >= 2 else 134) if (sub_esc or cred_esc) else 98)
        py1 = py0 + ph

        plate = f"m 58 {py0} l {px1} {py0} l {px1 - 32} {py1} l 34 {py1} l 48 {py0 + 18}"
        evs.append(AssEvent(0, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi + 20},{fo})\\1c&H0C080E&\\1a&H3A&\\bord0\\blur18\\shad0\\p1}}{plate}", 1))
        evs.append(AssEvent(0, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c&H141012&\\1a&H1E&\\bord1.4\\3c&H3300E6&\\3a&H3E&\\blur0.3\\shad0\\p1}}{plate}", 2))
        evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c&H3300E6&\\bord0\\blur0.2\\shad0\\p1}}m 54 {py0} l 66 {py0} l 44 {py1} l 32 {py1}", 3))
        crest = "m 72 94 l 84 56 l 90 90 m 86 96 l 100 48 l 106 92 m 100 94 l 116 62 l 118 96"
        evs.append(AssEvent(1, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c&H3300E6&\\1a&H38&\\bord3.0\\3c&H3300E6&\\3a&H50&\\blur5.0\\shad0\\p1}}{crest}", 4))
        evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c&H3300E6&\\bord0.5\\3c&HFAFAFA&\\blur0.2\\shad0\\p1}}{crest}", 5))
        evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos({slash_x},56)\\fad({fi},{fo})\\1c&H33CCFF&\\bord0\\blur0.2\\shad0\\p1}}m 12 0 l 20 0 l 8 36 l 0 36", 6))
        if sub_esc or cred_esc:
            rx1 = px1 - 46
            cw_clip = f"\\clip(124,102,124,122)\\t(80,420,0.6,\\clip(124,102,{rx1 + 12},122))"
            evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad(180,{fo}){cw_clip}\\1c&H3300E6&\\bord0\\blur0.2\\shad0\\p1}}m 128 109 l 260 109 l 268 103 l 274 115 l 282 109 l {rx1} 109 l {rx1 - 12} 113 l 282 113 l 274 119 l 268 107 l 260 113 l 128 113", 7))
        evs.append(AssEvent(1, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos({pref_x},56)\\fad({fi},{fo})\\fn{en_fam}{en_b}\\fs30\\fsp1.8\\1a&HFF&\\3c&H3300E6&\\3a&H42&\\bord4.8\\blur7.5\\shad0}}{tr_esc}", 8))
        evs.append(AssEvent(3, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos({pref_x},56)\\fad({fi},{fo})\\fn{en_fam}{en_b}\\fs30\\fsp1.8\\c&H33CCFF&\\blur0.2}}{tr_esc}", 9))
        evs.append(AssEvent(1, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos({title_x},50)\\fad({fi},{fo})\\fn{mfam}{mb}\\fs{mfs}\\fsp1.4\\1a&HFF&\\3c&H3300E6&\\3a&H3C&\\bord5.8\\blur8.8\\shad0}}{t_esc}", 10))
        evs.append(AssEvent(3, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos({title_x},50)\\fad({fi},{fo})\\fn{mfam}{mb}\\fs{mfs}\\fsp1.4\\blur0.3}}{t_esc}", 11))
        evs.append(AssEvent(3, s_cs, e_cs, "Tech_Meta", cid, f"{{\\an9\\pos({px1 - 18},46)\\fad({fi},{fo})\\c&H33CCFF&\\1a&H22&\\blur0.2}}{meta_esc}", 12))
        cred_y = 122
        if sub_esc:
            evs.append(AssEvent(3, _delayed_start(s_cs, e_cs, 12), e_cs, "Title_Sub", cid, f"{{\\an7\\pos({pref_x},122)\\fad({fi},{fo})\\blur0.3}}{sub_esc}", 13))
            cred_y = 160
        if cred_esc:
            evs.append(AssEvent(3, _delayed_start(s_cs, e_cs, 20), e_cs, "Title_Credits", cid, f"{{\\an7\\pos({pref_x},{cred_y})\\fad({fi},{fo})\\blur0.2}}{cred_esc}", 14))
        summary.append({"id": cid, "kind": kind, "start": cs_to_ass_time(s_cs), "end": cs_to_ass_time(e_cs), "title_jp": title_jp_raw})
    return evs, summary


@register_title_card("custom_vector")
def _card_custom_vector(
    resolved: list[tuple[int, int, int, int, dict[str, Any]]],
    theme: dict[str, Any],
    freg: FontRegistry,
) -> tuple[list[AssEvent], list[dict[str, Any]]]:
    """Generic palette-driven vector title card for new bands without custom Python code."""
    spec = (theme.get("vector_specs") or {}).get("title_card") or {}
    pal = theme.get("palette") or {}
    bg_col = str(spec.get("bg_color") or pal.get("veil_bg") or "&H141018&")
    acc_col = str(spec.get("accent_color") or next((v for k, v in pal.items() if isinstance(v, str) and v.startswith("&H")), "&HDDDDAA&"))
    jp_fam, jp_ttf, jp_b = freg.role_font("jp")
    zh_fam, zh_ttf, zh_b = freg.role_font("zh")
    en_fam, en_ttf, en_b = freg.role_font("en")
    evs: list[AssEvent] = []
    summary: list[dict[str, Any]] = []
    emblem = normalize_p_zero(str(spec.get("emblem_path") or "m 64 0 l 128 64 l 64 128 l 0 64"))
    emblem_p = max(1, int(spec.get("emblem_p_scale", 4)))

    for s_cs, e_cs, fi, fo, card in resolved:
        kind = card["_kind"]
        cid = sanitize_ass_field(str(card.get("id") or card.get("track") or kind))
        title_jp_raw = str(card.get("title_jp") or card.get("title_ja") or card.get("title") or "").strip()
        sub_zh_raw = str(card.get("display_line_zh") or card.get("title_zh") or card.get("subtitle_zh") or "").strip()
        cred_zh_raw = _format_performers_credits(
            card, kind, str(card.get("credits_line_zh") or card.get("credits_zh") or card.get("venue_zh") or card.get("credits") or "").strip(),
        )
        track_raw = str(card.get("track") or card.get("song_no") or card.get("track_label") or "").strip() or (
            {"opening": "LIVE", "ending": "FINALE", "curtain_call": "FINALE"}.get(kind, "SONG")
        )
        mttf = jp_ttf if has_cjk(title_jp_raw) else en_ttf
        mfam, mb = (jp_fam, jp_b) if has_cjk(title_jp_raw) else (en_fam, en_b)
        mfs = 34 if freg.measure_ttf_px(title_jp_raw, mttf, 40, 1.6) > 840 else 40
        tr_esc = freg.cmap_safe_span(escape_ass_text(track_raw), en_ttf, f"\\fn{en_fam}{en_b}\\fs28\\fsp2.0")
        t_esc = freg.cmap_safe_span(escape_ass_text(title_jp_raw), mttf, f"\\fn{mfam}{mb}\\fs{mfs}\\fsp1.6")
        sub_esc = freg.cmap_safe_span(escape_ass_text(sub_zh_raw), zh_ttf, f"\\fn{zh_fam}{zh_b}\\fs27\\fsp2.0") if sub_zh_raw else ""
        cred_esc = freg.cmap_safe_span(escape_ass_text(cred_zh_raw), zh_ttf, f"\\fn{zh_fam}{zh_b}\\fs20\\fsp0.8") if cred_zh_raw else ""
        cred_lines = (cred_esc.count(r"\N") + 1) if cred_esc else 0

        tr_w = freg.measure_ttf_px(track_raw, en_ttf, 28, 2.0)
        t_w = freg.measure_ttf_px(title_jp_raw, mttf, mfs, 1.6)
        sub_w = freg.measure_ttf_px(sub_zh_raw, zh_ttf, 27, 2.0) if sub_esc else 0.0
        cred_w = freg.measure_ttf_px(cred_zh_raw.replace("\n", r"\N"), zh_ttf, 20, 0.8) if cred_esc else 0.0

        px0, py0, tx = 42, 36, 118
        t_bar = int(round(tx + tr_w + 18))
        t_x = t_bar + 20
        pw = int(max(600, min(1280, max(t_x + t_w, tx + sub_w, tx + cred_w) + 68 - px0)))
        ph = (196 if cred_lines >= 2 else 166) if (sub_esc and cred_esc) else ((156 if cred_lines >= 2 else 132) if (sub_esc or cred_esc) else 98)
        px1, py1 = px0 + pw, py0 + ph

        evs.append(AssEvent(0, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi + 20},{fo + 20})\\1c{bg_col}\\1a&H34&\\bord0\\blur20\\shad0\\p1}}m {px0} {py0} l {px1} {py0} l {px1 - 40} {py1} l {px0} {py1}", 1))
        evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an5\\pos(82,78)\\fad({fi},{fo})\\1c{acc_col}\\bord0.8\\3c{bg_col}\\blur0.3\\shad0\\p{emblem_p}}}{emblem}", 2))
        evs.append(AssEvent(2, s_cs, e_cs, "FX_Draw", cid, f"{{\\an7\\pos(0,0)\\fad({fi},{fo})\\1c{acc_col}\\1a&H20&\\bord0\\blur0.2\\shad0\\p1}}m {t_bar} 58 l {t_bar + 2} 58 l {t_bar + 2} 96 l {t_bar} 96", 3))
        evs.append(AssEvent(3, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos({tx},62)\\fad({fi},{fo})\\fn{en_fam}{en_b}\\fs28\\fsp2.0\\c{acc_col}\\blur0.3}}{tr_esc}", 4))
        evs.append(AssEvent(3, s_cs, e_cs, "Title_Main", cid, f"{{\\an7\\pos({t_x},52)\\fad({fi},{fo})\\fn{mfam}{mb}\\fs{mfs}\\fsp1.6\\blur0.4}}{t_esc}", 5))
        cred_y = 118
        if sub_esc:
            evs.append(AssEvent(3, _delayed_start(s_cs, e_cs, 14), e_cs, "Title_Sub", cid, f"{{\\an7\\pos({tx},116)\\fad({fi},{max(280, fo - 20)})\\blur0.4}}{sub_esc}", 6))
            cred_y = 154
        if cred_esc:
            evs.append(AssEvent(3, _delayed_start(s_cs, e_cs, 22), e_cs, "Title_Credits", cid, f"{{\\an7\\pos({tx},{cred_y})\\fad({fi},{max(280, fo - 20)})\\blur0.3}}{cred_esc}", 7))
        summary.append({"id": cid, "kind": kind, "start": cs_to_ass_time(s_cs), "end": cs_to_ass_time(e_cs), "title_jp": title_jp_raw})
    return evs, summary


def render_title_cards(
    title_cards_data: dict[str, Any],
    first_vocal_by_ch: dict[str, int],
    max_dur_cs: int,
    theme: dict[str, Any],
    freg: FontRegistry,
) -> tuple[list[AssEvent], list[dict[str, Any]]]:
    plugin = theme["plugins"]["title_card"]
    if plugin not in TITLE_CARD_PLUGINS:
        load_external_plugins(theme)
    fn = TITLE_CARD_PLUGINS.get(plugin)
    if fn is None:
        raise KeyError(f"Unknown title_card plugin {plugin!r}; registered: {sorted(TITLE_CARD_PLUGINS)}")
    resolved = _resolve_card_spans(title_cards_data.get("cards") or [], plugin, first_vocal_by_ch, max_dur_cs)
    return fn(resolved, theme, freg)


# ---------------------------------------------------------------------------
# Unified Data-Driven Cue Renderer (Zero Band-Name Hardcoding)
# ---------------------------------------------------------------------------
def _fit_tag(text: str, ttf: str, fit_cfg: dict[str, Any] | None, freg: FontRegistry) -> str:
    if not fit_cfg or not text:
        return ""
    w = freg.measure_text(text, ttf, int(fit_cfg["fs"]), float(fit_cfg["fsp"]), mode=fit_cfg.get("width_mode"))
    return str(fit_cfg["tag"]) if w > float(fit_cfg["max_w"]) else ""


def _resolve_fade(cfg: dict[str, Any], dur_ms: int) -> tuple[int, int]:
    fi_div = int(cfg.get("fade_in_div", cfg.get("fade_div", 4)))
    fo_div = int(cfg.get("fade_out_div", cfg.get("fade_div", 4)))
    fi = min(int(cfg.get("fade_in", 180)), dur_ms // fi_div)
    fo = min(int(cfg.get("fade_out", 200)), dur_ms // fo_div)
    if "fade_min_in" in cfg:
        fi = min(int(cfg["fade_in"]), max(int(cfg["fade_min_in"]), dur_ms // fi_div))
    if "fade_min_out" in cfg:
        fo = min(int(cfg["fade_out"]), max(int(cfg["fade_min_out"]), dur_ms // fo_div))
    return fi, fo


def _resolve_cue_cfg(spec_key: str, theme: dict[str, Any]) -> dict[str, Any]:
    cues_cfg = theme["cues"]
    alias_key = cues_cfg.get(f"{spec_key}_alias")
    if alias_key:
        spec_key = str(alias_key)
    if spec_key in cues_cfg and isinstance(cues_cfg[spec_key], dict):
        return cues_cfg[spec_key]
    # Generic top-aligned fallback if a custom theme omits narration_top or relay
    if spec_key == "narration_top":
        base = dict(cues_cfg.get("chorus_bg_top") or cues_cfg.get("narration") or cues_cfg["lyric"])
        was_top = (int(base.get("an", 2)) == 8)
        base["an"] = 8
        y_jp_val = int(base.get("y_jp", 42))
        y_zh_val = int(base.get("y_zh", 88))
        base["y_jp"] = y_jp_val if (was_top and y_jp_val < 300) else 42
        base["y_jp_solo"] = base["y_jp"]
        base["y_zh"] = y_zh_val if (was_top and y_zh_val < 300) else 88
        base["divider"] = None
        return base
    if spec_key == "relay":
        base = dict(cues_cfg.get("spoken") or cues_cfg.get("mc") or cues_cfg["lyric"])
        if not base.get("speaker_badge"):
            plugins = theme.get("plugins") or {}
            b = plugins.get("speaker_badge_lyric") or plugins.get("speaker_badge_mc")
            if b:
                base["speaker_badge"] = b
                base.setdefault("speaker_y_bi", 904)
                base.setdefault("speaker_y_solo", 954)
        return base
    return cues_cfg["lyric"]


def convert_cues_unified(cues: list[TimedCue], theme: dict[str, Any], freg: FontRegistry) -> tuple[list[AssEvent], dict[str, int]]:
    load_external_plugins(theme)
    evs: list[AssEvent] = []
    counts: dict[str, int] = {}
    jp_fam, jp_ttf, jp_b = freg.role_font("jp")
    zh_fam, zh_ttf, zh_b = freg.role_font("zh")
    cues_cfg = theme["cues"]
    div_plugin = theme["plugins"]["divider"]
    vocable_hide_zh = bool(theme.get("vocable_hide_zh", True))
    min_anim_dur_ms = int(theme.get("min_anim_dur_ms", 150))
    actor_fallback_chapter = bool(theme.get("actor_fallback_chapter", False))

    for cue in cues:
        counts[cue.kind] = counts.get(cue.kind, 0) + 1
        s_cs, e_cs = cue.start_cs, cue.end_cs
        dur_ms = max(min_anim_dur_ms, (e_cs - s_cs) * 10)
        actor = sanitize_ass_field((cue.speaker or cue.chapter_id) if actor_fallback_chapter else cue.speaker)

        ja_esc = freg.cmap_safe_span(escape_ass_text(cue.ja), jp_ttf, f"\\fn{jp_fam}{jp_b}") if cue.ja else ""
        zh_esc = freg.cmap_safe_span(escape_ass_text(cue.zh), zh_ttf, f"\\fn{zh_fam}{zh_b}") if cue.zh else ""

        # ---- SFX Pulse ----
        if cue.kind == "sfx":
            scfg = cues_cfg["sfx"]
            y_jp = scfg["y_jp_upper"] if cue.track_slot == "sfx_upper" else scfg["y_jp"]
            y_zh = scfg["y_zh_upper"] if cue.track_slot == "sfx_upper" else scfg["y_zh"]
            pms = min(180, dur_ms // 3)
            fad = f"\\fad(60,{min(160, dur_ms // 3)})"
            sc = scfg["scale"]
            pg = f"\\fscx{sc}\\fscy{sc}\\t(0,{pms},\\fscx100\\fscy100)\\1a&HFF&\\3c{scfg['glow_3c']}\\3a{scfg['glow_3a']}\\bord{scfg['glow_bord']}\\blur{scfg['glow_blur']}\\shad0"
            pf = f"\\fscx{sc}\\fscy{sc}\\1c{scfg['fg_start_1c']}\\blur{scfg['fg_start_blur']}\\t(0,{pms},\\fscx100\\fscy100\\1c{scfg['fg_end_1c']}\\blur{scfg['fg_end_blur']})"
            if ja_esc:
                evs.append(AssEvent(0, s_cs, e_cs, scfg["jp_style"], actor, f"{{\\an2\\pos(960,{y_jp}){fad}{pg}}}{ja_esc}", 20))
                evs.append(AssEvent(2, s_cs, e_cs, scfg["jp_style"], actor, f"{{\\an2\\pos(960,{y_jp}){fad}{pf}}}{ja_esc}", 21))
            if zh_esc:
                evs.append(AssEvent(0, s_cs, e_cs, scfg["zh_style"], actor, f"{{\\an2\\pos(960,{y_zh}){fad}{pg}}}{zh_esc}", 22))
                evs.append(AssEvent(2, s_cs, e_cs, scfg["zh_style"], actor, f"{{\\an2\\pos(960,{y_zh}){fad}{pf}}}{zh_esc}", 23))
            continue

        # ---- Post-Silence Dramatic Climax Flash (e.g. ave_flash mode) ----
        if cue.is_climax_p2 and cues_cfg.get("climax_p2_mode") == "ave_flash":
            breathe_end = min(dur_ms, 3400)
            sseq = f"\\fscx106\\fscy106\\t(0,220,\\fscx103\\fscy103)\\t(220,650,\\fscx100\\fscy100)\\t(650,{breathe_end},\\fscx103\\fscy103)"
            gseq = f"{sseq}\\1a&HFF&\\3c&H3C1CE0&\\3a&H1E&\\bord9.0\\blur11.5\\t(0,220,\\bord11.5\\blur13.5\\3a&H12&)\\t(220,750,\\3c&H4216B8&\\bord6.8\\blur9.0\\3a&H44&)\\shad0"
            fjp = f"{sseq}\\1c&H5232F2&\\3c&H2A0C78&\\blur3.0\\t(0,220,\\1c&H4824E6&\\3c&H240A5E&\\blur2.8)\\t(220,650,\\1c&HF4EBF2&\\3c&H14081A&\\blur0.5)"
            fzh = f"{sseq}\\1c&H5232F2&\\3c&H2A0C78&\\blur3.2\\t(0,220,\\1c&H4824E6&\\3c&H240A5E&\\blur2.8)\\t(220,650,\\1c&HF8F4FA&\\3c&H14081A&\\blur0.6)"
            if ja_esc:
                evs.append(AssEvent(0, s_cs, e_cs, "Lyric_JP", actor, f"{{\\an2\\pos(960,962)\\fad(50,320){gseq}}}{ja_esc}", 20))
                evs.append(AssEvent(2, s_cs, e_cs, "Lyric_JP", actor, f"{{\\an2\\pos(960,962)\\fad(50,320){fjp}}}{ja_esc}", 21))
            if zh_esc:
                evs.append(AssEvent(0, s_cs, e_cs, "Lyric_ZH", actor, f"{{\\an2\\pos(960,1044)\\fad(50,320){gseq}}}{zh_esc}", 26))
                evs.append(AssEvent(2, s_cs, e_cs, "Lyric_ZH", actor, f"{{\\an2\\pos(960,1044)\\fad(50,320){fzh}}}{zh_esc}", 27))
            if ja_esc and zh_esc:
                render_divider(evs, div_plugin, s_cs, e_cs, cue.ja, cue.zh, 978, "climax", 50, 300, theme, freg)
            continue

        # ---- Resolve Theme Cue Spec ----
        spec_key = cue.kind
        if cue.kind == "chorus_bg" and cue.track_slot == "top_bg":
            spec_key = "chorus_bg_top"
        elif cue.kind == "narration" and cue.track_slot == "top_narr":
            spec_key = "narration_top"
        elif cue.is_climax_p2:
            spec_key = "rap" if cues_cfg.get("climax_p2_mode") == "ras_rap" else "climax"
        elif cue.kind == "vocable":
            if vocable_hide_zh:
                zh_esc = ""
            spec_key = "lyric"

        cfg = _resolve_cue_cfg(spec_key, theme)
        fi, fo = _resolve_fade(cfg, dur_ms)
        fad = f"\\fad({fi},{fo})"

        scale_tag = ""
        if "scale_tag" in cfg or "peak_scale_tag" in cfg:
            is_peak = cue.kind in ("climax", "shout") or cue.is_climax_p2
            scale_tag = cfg.get("peak_scale_tag", cfg.get("scale_tag", "")) if is_peak else cfg.get("scale_tag", "")
        elif cue.is_climax_p2 and cues_cfg.get("climax_p2_mode") == "mygo_breathe":
            scale_tag = f"\\fscx103\\fscy103\\t(0,300,\\fscx101\\fscy101)\\t(300,{min(dur_ms, 3200)},\\fscx103\\fscy103)"

        drift_tag = ""
        if cfg.get("drift"):
            dr = cfg["drift"]
            drift_tag = f"\\fsp{dr['start']}\\t(0,{min(dur_ms, int(dr['max_ms']))},\\fsp{dr['end']})"

        member_bar = theme.get("members_config", {}).get("default_bar_bgr", "&HDDBB77&")
        if cue.speaker and cfg.get("speaker_badge"):
            spk_y = int(cfg["speaker_y_bi"]) if (ja_esc and zh_esc) else int(cfg["speaker_y_solo"])
            _, member_bar = render_speaker_badge(evs, cfg["speaker_badge"], s_cs, e_cs, cue.speaker, spk_y, fi, fo, actor, theme, freg)

        jp_fit = _fit_tag(cue.ja, jp_ttf, cfg.get("jp_fit"), freg)
        zh_fit = _fit_tag(cue.zh, zh_ttf, cfg.get("zh_fit"), freg)
        an = int(cfg.get("an", 2))

        def _subst(layers: list[dict[str, Any]]) -> list[dict[str, Any]]:
            if not cfg.get("use_member_glow"):
                return layers
            return [{**l, "tags": str(l.get("tags", "")).replace("{MEMBER_BAR}", member_bar)} for l in layers]

        if ja_esc:
            y_jp = int(cfg["y_jp"]) if zh_esc else int(cfg["y_jp_solo"])
            emit_layered_text(evs, s_cs, e_cs, cfg["jp_style"], actor, 960, y_jp, an, ja_esc, _subst(cfg["jp_layers"]), f"{scale_tag}{fad}{drift_tag}{jp_fit}", 20)
        if zh_esc:
            emit_layered_text(evs, s_cs, e_cs, cfg["zh_style"], actor, 960, int(cfg["y_zh"]), an, zh_esc, _subst(cfg["zh_layers"]), f"{scale_tag}{fad}{drift_tag}{zh_fit}", 26)
        if ja_esc and zh_esc and cfg.get("divider"):
            dc = cfg["divider"]
            render_divider(evs, div_plugin, s_cs, e_cs, cue.ja, cue.zh, int(dc["y"]), dc["mode"], fi, fo, theme, freg, accent_bgr=member_bar)

    return evs, counts


def _ensure_synthesized_styles(
    theme_styles: list[str],
    events: list[AssEvent],
    freg: FontRegistry,
) -> list[str]:
    """Ensure dynamically referenced styles (such as `Title_Sub_JP`) exist in `[V4+ Styles]`."""
    styles = list(theme_styles)
    defined: dict[str, str] = {}
    for ln in styles:
        if ln.startswith("Style:"):
            parts = ln[6:].strip().split(",")
            if parts:
                defined[parts[0].strip()] = ln
    needed = {ev.style for ev in events}
    if "Title_Sub_JP" in needed and "Title_Sub_JP" not in defined:
        jp_fam, _, jp_b = freg.role_font("jp")
        bold_col = "-1" if "\\b1" in jp_b else "0"
        base_ln = defined.get("Title_Sub")
        if base_ln:
            parts = base_ln[6:].strip().split(",")
            parts[0] = "Title_Sub_JP"
            parts[1] = jp_fam
            if len(parts) > 7:
                parts[7] = bold_col
            styles.append("Style: " + ",".join(parts))
        else:
            styles.append(
                f"Style: Title_Sub_JP,{jp_fam},26,&H00F0EAEF,&H000000FF,&H0016081C,&H800A0410,{bold_col},-1,0,0,100,100,1.6,0,1,1.6,0.8,7,60,60,116,1"
            )
    return styles


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Unified Multi-Band Production ASS Builder.")
    ap.add_argument("--band", type=str, required=True, help="Band name/alias or theme JSON path.")
    ap.add_argument("--proj-dir", type=Path, required=True, help="Concert project directory containing manifest.json, align/, etc.")
    ap.add_argument("--trans-dir", type=Path, default=None, help="Translations directory (default: <proj-dir>/translations).")
    ap.add_argument("--probe", type=Path, default=None, help="Optional ffprobe JSON path.")
    ap.add_argument("--ocr-dir", type=Path, default=None, help="Optional OCR bottom-collision JSON dir.")
    ap.add_argument("--fonts-dir", type=Path, default=None, help="Cache dir for extracted static TTFs.")
    ap.add_argument("--tmp-dir", type=Path, default=None, help="D: drive temp dir.")
    ap.add_argument("--title", type=str, default=None, help="Override ASS Script Info Title.")
    ap.add_argument("--out-ass", type=Path, required=True, help="Output pre-embed raw ASS path.")
    ap.add_argument("--out-report", type=Path, default=None, help="Optional build report JSON path.")
    args = ap.parse_args()

    theme = load_theme(args.band)
    load_external_plugins(theme)
    proj = args.proj_dir.resolve()
    trans_dir = (args.trans_dir or (proj / "translations")).resolve()
    align_dir = proj / "align"
    ocr_dir = args.ocr_dir or (proj / "ocr")

    env_map = setup_d_drive_env(proj)
    auto_tmp = args.tmp_dir is None
    if auto_tmp:
        tmp_dir = Path(tempfile.mkdtemp(prefix="unified_ass_", dir=env_map["TMPDIR"]))
    else:
        tmp_dir = args.tmp_dir.resolve()
        tmp_dir.mkdir(parents=True, exist_ok=True)
        setup_d_drive_env(proj, extra={"TEMP": str(tmp_dir), "TMP": str(tmp_dir), "TMPDIR": str(tmp_dir)})

    try:
        fonts_dir = args.fonts_dir.resolve() if args.fonts_dir else (tmp_dir / f"fonts_{theme['band']}")
        freg = FontRegistry(theme, fonts_dir)

        manifest, _ = load_manifest(proj)
        master_dur = load_master_duration(proj, manifest, args.probe)
        max_dur_cs = int(math.floor(master_dur * 100.0 + 1e-9))

        ch_start_map: dict[str, float] = {}
        ch_type_map: dict[str, str] = {}
        song_chapters: list[str] = []
        for ch in manifest.get("chapters") or []:
            if not isinstance(ch, dict):
                continue
            cid = normalize_chapter_id(ch.get("chapter_id") or ch.get("id") or ch.get("chapter"))
            if not cid:
                continue
            ch_start_map[cid] = float(ch.get("start_sec", ch.get("start", 0.0)))
            ctype = str(ch.get("type") or "song").strip().lower()
            ch_type_map[cid] = ctype
            if is_song_chapter(ch):
                song_chapters.append(cid)

        ocr_spans = load_ocr_bottom_collision_spans(ocr_dir, ch_start_map)
        tc_cands = [trans_dir / "title_cards.json"] + resolve_dual_day_candidates(
            proj, ["translations/title_cards.json", "title_cards.json"],
        )
        tc_path = find_first_existing(tc_cands)
        title_cards_data = read_json(tc_path) if tc_path else {"cards": []}

        diagnostics: dict[str, Any] = {
            "band": theme["band"], "scheme": theme["scheme_name"],
            "master_duration_sec": master_dur, "max_dur_cs": max_dur_cs,
            "songs_loaded": [], "non_song_sources_loaded": [],
            "live_omitted_skipped": [], "chorus_bg_routed_top": [], "narration_routed_top": [],
            "overlaps_trimmed": 0, "short_durations_extended": 0,
        }

        all_cues: list[TimedCue] = []
        first_vocal_by_ch: dict[str, int] = {}

        for cid in song_chapters:
            b_cands = [
                trans_dir / "songs" / f"{cid}_bilingual.json",
                trans_dir / f"{cid}_bilingual.json",
            ] + resolve_dual_day_candidates(proj, [f"translations/songs/{cid}_bilingual.json", f"translations/{cid}_bilingual.json"])
            b_path = find_first_existing(b_cands)
            a_path = find_first_existing([align_dir / f"{cid}_aligned.json"])
            if not b_path or not a_path:
                raise FileNotFoundError(f"Missing song JSON for {cid}: b={b_path}, a={a_path}")
            ch_cues = build_song_cues(cid, read_json(b_path), read_json(a_path), ch_start_map.get(cid, 0.0), max_dur_cs, diagnostics)
            if ch_cues:
                first_vocal_by_ch[cid] = min(c.start_cs for c in ch_cues)
            all_cues.extend(ch_cues)
            diagnostics["songs_loaded"].append(cid)

        # Non-song tracks: ALWAYS scan narration_*_aligned.json & relay_*_aligned.json alongside mc_aligned.json
        non_song_files: list[Path] = []
        seen_paths: set[str] = set()

        def _add_ns_file(fp: Path | None) -> None:
            if fp is None or not fp.exists():
                return
            k = os.path.normcase(str(fp.resolve()))
            if k not in seen_paths:
                seen_paths.add(k)
                non_song_files.append(fp)

        mc_unified = find_first_existing([align_dir / "mc_aligned.json", trans_dir / "mc_aligned.json"])
        if mc_unified:
            _add_ns_file(mc_unified)
        else:
            if align_dir.exists():
                for pat in ("mc_*_aligned.json", "*_mc_aligned.json"):
                    for fp in sorted(align_dir.glob(pat)):
                        _add_ns_file(fp)
            if not non_song_files and (trans_dir / "mc").exists():
                for fp in sorted((trans_dir / "mc").glob("*.json")):
                    _add_ns_file(fp)

        # Always collect standalone narration & relay files regardless of mc_aligned.json presence
        if align_dir.exists():
            for pat in ("narration_*_aligned.json", "*_narration_aligned.json", "relay_*_aligned.json", "*_relay_aligned.json"):
                for fp in sorted(align_dir.glob(pat)):
                    _add_ns_file(fp)

        seen_ns_ch_kind: set[tuple[str, str]] = set()
        for fp in non_song_files:
            m_ch = re.search(r"ch0*(\d+)", fp.stem, re.I)
            fallback_ch = f"ch{int(m_ch.group(1)):02d}" if m_ch else ""
            items = extract_non_song_items(read_json(fp))
            built = build_non_song_cues(items, fallback_ch, ch_start_map, ch_type_map, ocr_spans, max_dur_cs, diagnostics)
            # Deduplicate only when a later standalone file duplicates an already-loaded (chapter_id, kind)
            fresh: list[TimedCue] = []
            file_keys: set[tuple[str, str]] = set()
            for cue in built:
                ck = (cue.chapter_id, cue.kind)
                if ck in seen_ns_ch_kind:
                    continue
                fresh.append(cue)
                file_keys.add(ck)
            seen_ns_ch_kind.update(file_keys)
            if fresh:
                all_cues.extend(fresh)
                diagnostics["non_song_sources_loaded"].append(fp.name)

        enforce_track_hygiene(all_cues, max_dur_cs, diagnostics)
        card_evs, card_summary = render_title_cards(title_cards_data, first_vocal_by_ch, max_dur_cs, theme, freg)
        cue_evs, kind_counts = convert_cues_unified(all_cues, theme, freg)
        all_events = card_evs + cue_evs
        final_styles = _ensure_synthesized_styles(theme["styles"], all_events, freg)

        title = sanitize_ass_field(args.title or theme["default_title"])
        script_info = [
            "[Script Info]",
            *theme.get("header_comments", []),
            f"Title: {title}",
            "ScriptType: v4.00+",
            "WrapStyle: 0",
            "ScaledBorderAndShadow: yes",
            "YCbCr Matrix: TV.709",
            "PlayResX: 1920",
            "PlayResY: 1080",
            "Timer: 100.0000",
        ]

        # Stage, audit all hard gates, and commit atomically ONLY on PASS
        staged_ass = tmp_dir / f"{args.out_ass.stem}.staged.ass"
        raw_bytes = write_ass_bom_crlf(staged_ass, script_info, final_styles, all_events)
        audit = audit_ass_hard_gates(staged_ass, all_cues, all_events, freg, max_dur_cs)
        if not audit["passed"]:
            raise RuntimeError(
                f"PRE-FLIGHT HARD GATE FAILED for {args.out_ass}:\n{json.dumps(audit, ensure_ascii=False, indent=2)}"
            )

        args.out_ass.parent.mkdir(parents=True, exist_ok=True)
        out_tmp = args.out_ass.parent / f".{args.out_ass.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            out_tmp.write_bytes(raw_bytes)
            os.replace(out_tmp, args.out_ass)
        except BaseException:
            try:
                out_tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        report = {
            "band": theme["band"], "output_ass": str(args.out_ass),
            "ass_bytes": len(raw_bytes),
            "title_cards_count": len(card_summary),
            "logical_cues_count": len(all_cues),
            "cue_kinds": dict(sorted(kind_counts.items())),
            "total_ass_events": len(all_events),
            "hard_gate_audit": audit, "diagnostics": diagnostics,
        }
        if args.out_report:
            atomic_write_json(args.out_report, report)

        print(
            f"[build_ass_unified] PASS [{theme['band']}] | songs={len(diagnostics['songs_loaded'])} "
            f"cards={len(card_summary)} cues={len(all_cues)} ({dict(sorted(kind_counts.items()))}) -> "
            f"{len(all_events)} events ({len(raw_bytes):,} B) | Rule#10=0 BOM=True CRLF=True missing=0",
            flush=True,
        )
        return 0
    finally:
        if auto_tmp:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
