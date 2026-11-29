#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Deterministic merger building `<proj>/translations/mc_bilingual.json` skeleton.

Merges per-MC ASR transcripts (`mc_asr/<mid>_whisper_mc.json`) with optional
voiceprint diarization outputs (`preview/mc_contact_sheets/<mid>_speakers.json`)
into an `align_mc.py`-compatible `translations/mc_bilingual.json` draft:

  - Auto-fills `speaker` (`speaker_locked: true`, `needs_speaker_review: false`)
    ONLY when voiceprint gating accepted the utterance without overlap.
  - Leaves `speaker: ""` & `needs_speaker_review: true` (preserving
    `top1_candidate`, `top1_prob`, `margin`, `overlap`) for uncertain,
    overlapping, or cold-start cues.
  - Flags low-confidence, VAD-gap-recovered, or Pass-1/Pass-2-diverged cues
    with `needs_text_review: true`.
  - Refuses to overwrite an existing `mc_bilingual.json` containing non-empty
    `zh` translations unless `--force` is passed.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Any

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from lcs_common import (  # noqa: E402
    LIB_ROOT,
    atomic_write_json,
    find_first_existing,
    load_manifest,
    meta_abs_start,
    normalize_chapter_id,
    read_json,
    setup_d_drive_env,
)

MC_FALLBACK_TYPES = frozenset({"mc", "narration", "relay", "curtain_call"})
_PUNCT_WS_RE = re.compile(r"[\s、。，．・,.\-!?！？「」『』（）()\[\]…~～ー]+")
_ROLE_INSTRUMENT_KW: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("vo", ("ボーカル", "ヴォーカル", "歌")),
    ("gt", ("ギター",)),
    ("ba", ("ベース",)),
    ("dr", ("ドラム",)),
    ("key", ("キーボード",)),
    ("dj", ("dj", "ディージェイ")),
)
_VOCATIVE_SUFFIX_RE = (
    r"(?:ちゃん|さん|くん|さま|様|先輩|姉|ねえ|ねぇ|って|は|、|！|!|？|\?|"
    r"どう|さあ|さぁ|お願い|ありがと|よろしく|の方|見て|聞いて)"
)
_VOCATIVE_PREFIX_RE = r"(?:ねえ|ねぇ|なあ|なぁ|おい|ほら|ちょっと|じゃあ|じゃ|次|続いて|ありがとう)[\s、]*"
_SELF_PRONOUN_RE = r"(?:私|わたし|ワタシ|あたし|僕|ぼく|ボク|俺|おれ|オレ)"


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if val is None or isinstance(val, bool) or val == "":
        return default
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _norm_compare_text(text: str) -> str:
    return _PUNCT_WS_RE.sub("", text).strip().lower()


def _flatten_existing_items(data: Any) -> list[dict[str, Any]]:
    """Mirror `align_mc.flatten_mc_bilingual` to inspect existing translations safely."""
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        for key in ("segments", "lines"):
            val = data.get(key)
            if isinstance(val, list):
                return [x for x in val if isinstance(x, dict)]
        out: list[dict[str, Any]] = []
        for key in ("mcs", "mc_segments", "groups", "chapters"):
            val = data.get(key)
            if isinstance(val, list):
                for grp in val:
                    if not isinstance(grp, dict):
                        continue
                    for item in grp.get("segments") or grp.get("lines") or []:
                        if isinstance(item, dict):
                            out.append(item)
                if out:
                    return out
    return []


def check_existing_translations(out_path: Path, *, force: bool) -> str | None:
    """Return an error message if `out_path` has non-empty `zh` translations and `force` is False."""
    if force or not out_path.exists():
        return None
    try:
        existing = read_json(out_path)
    except Exception as exc:
        return (
            f"REFUSED: existing {out_path} could not be parsed ({exc}). "
            "Pass --force to overwrite."
        )
    items = _flatten_existing_items(existing)
    translated = sum(1 for it in items if str(it.get("zh") or "").strip())
    if translated > 0:
        return (
            f"REFUSED: {out_path} already contains {translated} non-empty 'zh' translation(s). "
            "Pass --force to overwrite."
        )
    return None


def _speaker_display_name(utt: dict[str, Any]) -> str:
    for key in ("character_zh", "va_name_zh", "speaker_id", "speaker_va"):
        val = str(utt.get(key) or "").strip()
        if val:
            return val
    return ""


def _utt_auto_accepted(utt: dict[str, Any]) -> bool:
    if "auto_accepted" in utt:
        return bool(utt["auto_accepted"])
    return bool(utt.get("auto_accept", False))


def match_speaker_utterance(
    seg_idx: int,
    s0: float,
    s1: float,
    utterances: list[dict[str, Any]],
    utt_by_idx: dict[int, dict[str, Any]],
    *,
    min_overlap_ratio: float = 0.35,
) -> tuple[dict[str, Any] | None, bool]:
    """Match an ASR segment to a `*_speakers.json` utterance.

    Returns `(matched_utterance, multi_speaker_conflict)`.
    """
    if not utterances:
        return None, False

    seg_dur = max(1e-6, s1 - s0)

    # 1. Exact cue index match with timestamp sanity check
    cand = utt_by_idx.get(seg_idx)
    if cand is not None:
        u0 = _safe_float(cand.get("start"), -1.0)
        u1 = _safe_float(cand.get("end"), -1.0)
        if u0 is not None and u1 is not None and u1 > u0:
            ov = max(0.0, min(s1, u1) - max(s0, u0))
            close_bounds = abs(u0 - s0) <= 0.40 and abs(u1 - s1) <= 0.40
            if close_bounds or ov > 0.0:
                return cand, False

    # 2. Timestamp overlap fallback
    best_u: dict[str, Any] | None = None
    best_ratio = 0.0
    best_ov = 0.0
    sig_speakers: set[str] = set()

    for u in utterances:
        u0 = _safe_float(u.get("start"))
        u1 = _safe_float(u.get("end"))
        if u0 is None or u1 is None or u1 <= u0:
            continue
        ov = max(0.0, min(s1, u1) - max(s0, u0))
        if ov <= 0.0:
            continue
        u_dur = max(1e-6, u1 - u0)
        ratio = ov / min(seg_dur, u_dur)
        if ov >= 0.25 and (ov / seg_dur) >= 0.25:
            spk_key = str(u.get("speaker_va") or u.get("speaker_id") or u.get("character_zh") or "").strip()
            if spk_key:
                sig_speakers.add(spk_key)
        if (ratio > best_ratio) or (abs(ratio - best_ratio) <= 1e-6 and ov > best_ov):
            best_ratio = ratio
            best_ov = ov
            best_u = u

    if best_u is not None and best_ratio >= min_overlap_ratio:
        return best_u, (len(sig_speakers) >= 2)
    return None, False


def detect_text_review_reasons(seg: dict[str, Any], ja: str, *, low_logprob: float = -0.50) -> list[str]:
    """Identify whether an ASR segment needs human text verification."""
    reasons: list[str] = []

    lp = _safe_float(seg.get("avg_logprob"))
    if lp is not None and lp < low_logprob:
        reasons.append("low_logprob")

    nsp = _safe_float(seg.get("no_speech_prob"))
    if nsp is not None and nsp > 0.60:
        reasons.append("high_no_speech")

    words = seg.get("words")
    if isinstance(words, list) and words:
        probs = [
            p
            for w in words
            if isinstance(w, dict)
            for p in (_safe_float(w.get("probability", w.get("prob"))),)
            if p is not None
        ]
        if probs and (sum(probs) / len(probs)) < 0.55:
            reasons.append("low_word_prob")

    if bool(seg.get("recovered_vad_gap")):
        reasons.append("vad_gap")

    diverged = any(
        bool(seg.get(k))
        for k in ("haas_diverged", "pass_diverged", "kw_diverged", "diverged", "pass1_pass2_diverged")
    )
    if not diverged:
        for pk in ("pass1_text", "haas_pass1_text", "p1_text"):
            p1_val = seg.get(pk)
            if isinstance(p1_val, str) and p1_val.strip():
                if _norm_compare_text(p1_val) != _norm_compare_text(ja):
                    diverged = True
                    break
    if diverged:
        reasons.append("pass_diverged")

    extra_flags = seg.get("review_flags") or seg.get("flags")
    if isinstance(extra_flags, list):
        for fl in extra_flags:
            s = str(fl).strip()
            if s and s not in reasons:
                reasons.append(s)

    if bool(seg.get("needs_text_review") or seg.get("needs_review")) and not reasons:
        reasons.append("flagged_by_asr")

    return reasons


def _rel_display(path: Path | None, root: Path) -> str | None:
    if path is None:
        return None
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _is_ascii_word(s: str) -> bool:
    return bool(s) and all(ord(ch) < 128 for ch in s)


def _name_pattern(term: str) -> str:
    esc = re.escape(term)
    if _is_ascii_word(term):
        return rf"(?<![A-Za-z0-9_]){esc}(?![A-Za-z0-9_])"
    return esc


def _extract_given_tokens(full_name: str) -> list[str]:
    """Derive short given-name call tokens from a JP full name (e.g. '千早愛音' -> '愛音', '長崎そよ' -> 'そよ')."""
    s = (full_name or "").strip()
    if not s or _is_ascii_word(s):
        return []
    out: list[str] = []
    if " " in s or "　" in s:
        parts = [p.strip() for p in re.split(r"[\s　]+", s) if p.strip()]
        if len(parts) >= 2 and parts[-1]:
            out.append(parts[-1])
        return out
    # Split kanji surname + kana given name (e.g. 長崎そよ -> そよ)
    m_kana = re.match(r"^[\u4e00-\u9fff]{1,3}([\u3041-\u3096\u30a1-\u30faー]{2,})$", s)
    if m_kana:
        out.append(m_kana.group(1))
        return out
    # 3-char (e.g. 高松燈 -> 燈) or 4-char (e.g. 千早愛音 -> 愛音, 椎名立希 -> 立希) JP names
    if len(s) == 4 and all("\u4e00" <= ch <= "\u9fff" for ch in s):
        out.append(s[2:])
    elif len(s) == 3 and all("\u4e00" <= ch <= "\u9fff" for ch in s):
        out.append(s[2:])
    return out


def _instruments_from_role(role: str) -> list[str]:
    rl = (role or "").lower()
    kws: list[str] = []
    for prefix, jp_words in _ROLE_INSTRUMENT_KW:
        if re.search(rf"(?<![a-z]){re.escape(prefix)}(?:\.|(?![a-z]))", rl):
            for w in jp_words:
                if w not in kws:
                    kws.append(w)
    return kws


def _compile_member_profiles(glossary: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(glossary, dict):
        return []
    raw_members = glossary.get("members")
    if not isinstance(raw_members, list):
        return []

    profiles: list[dict[str, Any]] = []
    for m in raw_members:
        if not isinstance(m, dict):
            continue
        canonical = ""
        for ck in ("character_full_zh", "character_zh", "display_zh", "cast_zh", "character_stage", "name", "speaker_id"):
            val = str(m.get(ck) or "").strip()
            if val:
                canonical = val
                break
        if not canonical:
            continue

        nicknames: list[str] = []
        names: list[str] = []
        all_keys: set[str] = {canonical.lower()}

        def _add_nick(val: Any) -> None:
            if isinstance(val, dict):
                val = val.get("jp") or val.get("name") or ""
            s = str(val or "").strip()
            if s and len(s) >= 2 and s not in nicknames:
                nicknames.append(s)
                all_keys.add(s.lower())

        def _add_name(val: Any) -> None:
            s = str(val or "").strip()
            if s and s not in names:
                names.append(s)
                all_keys.add(s.lower())

        for nk in m.get("character_nicknames") or []:
            _add_nick(nk)
        for nk in m.get("cast_nicknames") or []:
            _add_nick(nk)
        for nk in m.get("nicknames") or []:
            _add_nick(nk)

        for fk in (
            "character_full_jp",
            "character_jp",
            "character_stage",
            "character_stage_kana",
            "character_full_zh",
            "character_zh",
            "cast_jp",
            "cast_zh",
            "name",
            "speaker_id",
            "va_id",
        ):
            v = str(m.get(fk) or "").strip()
            if v:
                _add_name(v)
                for tok in _extract_given_tokens(v):
                    _add_name(tok)

        for fk_kana in ("character_full_kana", "cast_kana"):
            v = str(m.get(fk_kana) or "").strip()
            if v:
                for tok in _extract_given_tokens(v):
                    if len(tok) >= 2:
                        _add_name(tok)

        for al in m.get("aliases") or []:
            s = str(al or "").strip()
            if s:
                _add_name(s)

        profiles.append(
            {
                "canonical": canonical,
                "all_keys": all_keys,
                "nicknames": sorted(nicknames, key=len, reverse=True),
                "names": sorted(names, key=len, reverse=True),
                "instruments": _instruments_from_role(str(m.get("role") or "")),
            }
        )
    return profiles


def _load_band_glossary_and_roster(proj_dir: Path, band: str | None) -> dict[str, Any] | None:
    """Load optional band glossary + `library/voices/bands.json` member roster into one merged dict."""
    bands_p = LIB_ROOT / "voices" / "bands.json"
    resolved_band = (band or "").strip().lower()
    roster_members: list[dict[str, Any]] = []

    if resolved_band and bands_p.is_file():
        try:
            vb = read_json(bands_p)
            vas = vb.get("vas") or {}
            for bkey, binfo in (vb.get("bands") or {}).items():
                if not isinstance(binfo, dict):
                    continue
                aliases = {bkey.lower()} | {str(a).strip().lower() for a in (binfo.get("aliases") or [])}
                if resolved_band in aliases:
                    resolved_band = bkey
                    for mem in binfo.get("members") or []:
                        if not isinstance(mem, dict):
                            continue
                        rec = dict(mem)
                        va = vas.get(str(mem.get("va_id") or ""))
                        if isinstance(va, dict):
                            rec.setdefault("cast_jp", va.get("name_jp", ""))
                            rec.setdefault("cast_zh", va.get("name_zh", ""))
                        roster_members.append(rec)
                    break
        except Exception:
            pass

    gloss_cands: list[Path] = [
        proj_dir / "research" / "mc_glossary.json",
        proj_dir.parent / "research" / "mc_glossary.json",
    ]
    if resolved_band:
        gloss_cands.append(LIB_ROOT / "glossaries" / f"{resolved_band}.json")

    gloss_p = find_first_existing(gloss_cands)
    gloss_members: list[dict[str, Any]] = []
    if gloss_p is not None:
        try:
            gd = read_json(gloss_p)
            if isinstance(gd, dict) and isinstance(gd.get("members"), list):
                gloss_members = [dict(m) for m in gd["members"] if isinstance(m, dict)]
        except Exception:
            pass

    if not gloss_members and not roster_members:
        return None

    # Merge roster fields into glossary members by speaker_id / va_id / character_zh / cast_jp
    merged = list(gloss_members)
    for rm in roster_members:
        rm_keys = {
            str(rm.get(k) or "").strip().lower()
            for k in ("speaker_id", "va_id", "character_zh", "character_jp", "cast_jp", "cast_zh")
            if str(rm.get(k) or "").strip()
        }
        matched = None
        for gm in merged:
            gm_keys = {
                str(gm.get(k) or "").strip().lower()
                for k in ("speaker_id", "va_id", "character_full_zh", "character_zh", "character_stage", "cast_jp", "cast_zh")
                if str(gm.get(k) or "").strip()
            }
            if rm_keys & gm_keys:
                matched = gm
                break
        if matched is not None:
            for k in ("role", "va_id", "speaker_id", "character_zh", "character_jp", "cast_jp", "cast_zh"):
                if not matched.get(k) and rm.get(k):
                    matched[k] = rm[k]
            existing_al = list(matched.get("aliases") or [])
            for al in rm.get("aliases") or []:
                if al not in existing_al:
                    existing_al.append(al)
            if existing_al:
                matched["aliases"] = existing_al
        else:
            merged.append(rm)

    return {"band": resolved_band, "members": merged}


def _detect_self_intro(ja: str, profiles: list[dict[str, Any]]) -> str:
    if not ja or not profiles:
        return ""
    # Count which instruments uniquely identify a single member (e.g. Dr./Ba./Key./DJ)
    inst_owners: dict[str, list[str]] = {}
    for prof in profiles:
        for kw in prof["instruments"]:
            inst_owners.setdefault(kw, []).append(prof["canonical"])

    for prof in profiles:
        call_terms = [t for t in (prof["names"] + prof["nicknames"]) if len(t) >= 2]
        short_terms = [t for t in prof["names"] if len(t) == 1]

        # 1. `<instrument>(担当)?の<name>`
        if prof["instruments"]:
            inst_alt = "|".join(re.escape(w) for w in prof["instruments"])
            for term in call_terms + short_terms:
                pat = rf"(?:{inst_alt})(?:担当)?(?:の|、|\s)*{_name_pattern(term)}"
                if re.search(pat, ja, re.IGNORECASE):
                    return prof["canonical"]

        # 2. `私は<name>です` / `僕<name>だよ`
        for term in call_terms + short_terms:
            pat = rf"{_SELF_PRONOUN_RE}(?:は|も|が)?[\s、]*{_name_pattern(term)}(?:です|だよ|だ|でーす|と申します)"
            if re.search(pat, ja, re.IGNORECASE):
                return prof["canonical"]

        # 3. Standalone `<name>(役...)?です` (require >=2 chars to avoid 1-kanji false hits)
        for term in call_terms:
            pat = rf"(?:^|[、。！!？?\s「]){_name_pattern(term)}(?:役(?:の[^、。！!？?]{{1,10}})?)?(?:です|だよ|でーす|と申します)(?:[！!。、\s」]|$)"
            if re.search(pat, ja, re.IGNORECASE):
                return prof["canonical"]

    # 4. Unique instrument role with first-person pronoun (`私はドラム担当です` -> sole drummer)
    for kw, owners in inst_owners.items():
        if len(owners) == 1:
            pat = rf"{_SELF_PRONOUN_RE}[^、。]{{0,8}}{re.escape(kw)}(?:担当|弾いて|叩いて|やって|です)"
            if re.search(pat, ja, re.IGNORECASE):
                return owners[0]
    return ""


def _detect_addressed_members(ja: str, profiles: list[dict[str, Any]], *, skip_canonical: str = "") -> list[str]:
    if not ja or not profiles:
        return []
    excluded: list[str] = []
    for prof in profiles:
        canon = prof["canonical"]
        if canon == skip_canonical or canon in excluded:
            continue
        hit = False
        # 1. Explicit glossary nicknames (>=2 chars, e.g. りっきー, そよりん, らーなちゃん)
        for nk in prof["nicknames"]:
            if re.search(_name_pattern(nk), ja, re.IGNORECASE):
                hit = True
                break
        # 2. Member names with vocative/addressing cues
        if not hit:
            for nm in prof["names"]:
                np = _name_pattern(nm)
                if len(nm) >= 2:
                    if (
                        re.search(rf"{np}{_VOCATIVE_SUFFIX_RE}", ja, re.IGNORECASE)
                        or re.search(rf"{_VOCATIVE_PREFIX_RE}{np}", ja, re.IGNORECASE)
                        or re.search(rf"(?:^|[\s「、]){np}(?:[、！!？?\s]|$)", ja, re.IGNORECASE)
                    ):
                        hit = True
                        break
                elif len(nm) == 1:
                    # Guard 1-char names (e.g. 燈/灯) from matching compounds like 点灯/電燈
                    if (
                        re.search(rf"(?:^|[^\u4e00-\u9fff]){np}{_VOCATIVE_SUFFIX_RE}", ja)
                        or re.search(rf"{_VOCATIVE_PREFIX_RE}{np}(?:[^\u4e00-\u9fff]|$)", ja)
                        or re.search(rf"(?:^|[\s「、]){np}[、！!？?\s]", ja)
                    ):
                        hit = True
                        break
        if hit:
            excluded.append(canon)
    return excluded


def _dominant_diar_speaker(turns: list[dict[str, Any]], t0: float, t1: float) -> Any:
    totals: dict[Any, float] = {}
    for seg in turns:
        if not isinstance(seg, dict):
            continue
        s0 = _safe_float(seg.get("start"))
        s1 = _safe_float(seg.get("end"))
        spk = seg.get("speaker")
        if s0 is None or s1 is None or s1 <= s0 or spk is None:
            continue
        ov = max(0.0, min(t1, s1) - max(t0, s0))
        if ov > 0.0:
            totals[spk] = totals.get(spk, 0.0) + ov
    if not totals:
        return None
    return max(totals.items(), key=lambda kv: kv[1])[0]


def _diar_speaker_changed(
    turns: list[dict[str, Any]] | None,
    prev_s: float,
    prev_e: float,
    cur_s: float,
    cur_e: float,
) -> bool:
    if not turns:
        return False
    p_spk = _dominant_diar_speaker(turns, prev_s, prev_e)
    c_spk = _dominant_diar_speaker(turns, cur_s, cur_e)
    if p_spk is not None and c_spk is not None and p_spk != c_spk:
        return True
    # Also detect an intervening distinct speaker turn (>=0.25s) in the gap
    if p_spk is not None and cur_s > prev_e:
        for seg in turns:
            if not isinstance(seg, dict):
                continue
            s0 = _safe_float(seg.get("start"))
            s1 = _safe_float(seg.get("end"))
            spk = seg.get("speaker")
            if s0 is None or s1 is None or spk is None or spk == p_spk:
                continue
            if max(0.0, min(cur_s, s1) - max(prev_e, s0)) >= 0.25:
                return True
    return False


def apply_contextual_speaker_suggestions(
    rows: list[dict[str, Any]],
    glossary: dict[str, Any] | None = None,
    diar_turns: list[dict[str, Any]] | dict[str, list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Annotate unlocked MC cues with soft `excluded_speakers`, `suggested_speaker`, and `suggestion_reason`.

    Strict invariants:
      - NEVER modifies `speaker_locked == True` cues.
      - NEVER overwrites `speaker` (remains `""`) or clears `needs_speaker_review` (`True`) on unlocked cues.
    """
    profiles = _compile_member_profiles(glossary)
    alias_to_canon: dict[str, str] = {}
    for prof in profiles:
        for k in prof["all_keys"]:
            alias_to_canon.setdefault(k, prof["canonical"])

    def _canon(name: str) -> str:
        s = (name or "").strip()
        if not s:
            return ""
        return alias_to_canon.get(s.lower(), s)

    def _turns_for_row(row: dict[str, Any]) -> list[dict[str, Any]] | None:
        if isinstance(diar_turns, list):
            return diar_turns
        if isinstance(diar_turns, dict):
            for key in (row.get("mc_id"), row.get("chapter_id")):
                if key and key in diar_turns:
                    return diar_turns[str(key)]
        return None

    for idx, row in enumerate(rows):
        if not isinstance(row, dict) or bool(row.get("speaker_locked")):
            continue

        ja = str(row.get("ja") or "").strip()
        self_intro = _detect_self_intro(ja, profiles)
        excluded = _detect_addressed_members(ja, profiles, skip_canonical=self_intro)
        excl_set = set(excluded)

        top1_raw = str(row.get("top1_candidate") or "").strip()
        top1_canon = _canon(top1_raw)
        top1_prob = _safe_float(row.get("top1_prob"), 0.0) or 0.0
        top2_raw = str(row.get("top2_candidate") or "").strip()
        top2_canon = _canon(top2_raw)
        is_overlap = bool(row.get("overlap", False))

        rel_s = _safe_float(row.get("rel_start"))
        rel_e = _safe_float(row.get("rel_end"))
        dur = (rel_e - rel_s) if (rel_s is not None and rel_e is not None and rel_e > rel_s) else None

        suggested = ""
        reason = ""

        # 1. Self-intro / instrument match
        if self_intro:
            suggested = self_intro
            reason = "self_intro"
        # 2a. Direct-address excluded top1 -> promote non-excluded top2
        elif top1_raw and top1_canon in excl_set and top2_raw and top2_canon not in excl_set:
            suggested = top2_raw
            reason = f"addressed:{top1_canon}->top2"
        else:
            # 3. Short-gap continuity after a locked speaker cue (dur <= 2.5s, gap <= 1.0s, no overlap, no diar turn change)
            short_cont_spk = ""
            if idx > 0 and (not is_overlap) and dur is not None and dur <= 2.5 and rel_s is not None and rel_e is not None:
                prev = rows[idx - 1]
                if isinstance(prev, dict) and bool(prev.get("speaker_locked")):
                    same_mc = (prev.get("mc_id") == row.get("mc_id"))
                    prev_spk = str(prev.get("speaker") or "").strip()
                    prev_s = _safe_float(prev.get("rel_start"))
                    prev_e = _safe_float(prev.get("rel_end"))
                    if (
                        same_mc
                        and prev_spk
                        and _canon(prev_spk) not in excl_set
                        and prev_s is not None
                        and prev_e is not None
                        and -0.05 <= (rel_s - prev_e) <= 1.0
                    ):
                        turns = _turns_for_row(row)
                        if not _diar_speaker_changed(turns, prev_s, prev_e, rel_s, rel_e):
                            short_cont_spk = prev_spk

            if short_cont_spk and (
                not top1_raw or top1_canon in excl_set or top1_prob < 0.70 or _canon(short_cont_spk) == top1_canon
            ):
                suggested = short_cont_spk
                reason = "short_gap_continuity"
            # 2b. Clean unexcluded voiceprint top1 with decent probability
            elif top1_raw and top1_canon not in excl_set and (not is_overlap) and top1_prob >= 0.55:
                suggested = top1_raw
                if excluded:
                    tags = ",".join(f"addressed:{x}" for x in excluded)
                    reason = f"voiceprint_top1_filtered({tags})"
                else:
                    reason = "voiceprint_top1"

        row["excluded_speakers"] = excluded
        row["suggested_speaker"] = suggested
        row["suggestion_reason"] = reason

    return rows


def build_mc_bilingual_draft(
    proj_dir: Path,
    manifest: dict[str, Any],
    *,
    mc_asr_dir: Path | None = None,
    speakers_dir: Path | None = None,
    mc_ids: set[str] | None = None,
    low_logprob: float = -0.50,
    min_overlap_ratio: float = 0.35,
    band: str | None = None,
    glossary: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Build the `mc_bilingual.json` skeleton dict and return `(payload, warnings)`."""
    warnings: list[str] = []
    proj = proj_dir.resolve()
    asr_dir = mc_asr_dir.resolve() if mc_asr_dir is not None else (proj / "mc_asr")
    spk_dir = speakers_dir.resolve() if speakers_dir is not None else (proj / "preview" / "mc_contact_sheets")
    eff_band = (band or str(manifest.get("band") or "")).strip() or None
    eff_glossary = glossary if glossary is not None else _load_band_glossary_and_roster(proj, eff_band)

    ch_map: dict[str, dict[str, Any]] = {}
    for ch in manifest.get("chapters") or []:
        if not isinstance(ch, dict):
            continue
        raw_cid = str(ch.get("chapter_id") or ch.get("id") or "").strip()
        if raw_cid:
            ch_map[raw_cid] = ch
            norm_cid = normalize_chapter_id(raw_cid)
            if norm_cid:
                ch_map[norm_cid] = ch

    mc_metas = manifest.get("mc_segments")
    if not isinstance(mc_metas, list) or not mc_metas:
        mc_metas = [
            {
                "mc_id": str(c.get("chapter_id") or c.get("id") or ""),
                "chapter_id": str(c.get("chapter_id") or c.get("id") or ""),
                "abs_start_sec": c.get("start_sec", 0.0),
                "abs_end_sec": c.get("end_sec", 0.0),
                "type": c.get("type", "mc"),
            }
            for c in (manifest.get("chapters") or [])
            if isinstance(c, dict) and str(c.get("type") or "").strip().lower() in MC_FALLBACK_TYPES
        ]

    wanted_norm: set[str] | None = None
    if mc_ids:
        wanted_norm = set()
        for raw_id in mc_ids:
            s = raw_id.strip().lower()
            if s:
                wanted_norm.add(s)
                norm = normalize_chapter_id(s)
                if norm:
                    wanted_norm.add(norm)

    segments_out: list[dict[str, Any]] = []
    mc_groups_out: list[dict[str, Any]] = []
    diar_turns_by_mc: dict[str, list[dict[str, Any]]] = {}
    global_idx = 0

    for m in mc_metas:
        if not isinstance(m, dict):
            continue
        mc_id = str(m.get("mc_id") or m.get("id") or m.get("chapter_id") or "").strip()
        if not mc_id:
            continue
        raw_cid = str(m.get("chapter_id") or m.get("id") or mc_id).strip()
        chapter_id = normalize_chapter_id(raw_cid) or raw_cid

        if wanted_norm is not None:
            keys = {mc_id.lower(), normalize_chapter_id(mc_id), raw_cid.lower(), chapter_id.lower()}
            if not (keys & wanted_norm):
                continue

        asr_candidates: list[Path] = [
            asr_dir / f"{mc_id}_whisper_mc.json",
            asr_dir / f"{mc_id.lower()}_whisper_mc.json",
            asr_dir / f"{chapter_id}_whisper_mc.json",
        ]
        if mc_asr_dir is None:
            legacy_asr = proj / "audio" / "mc_asr"
            asr_candidates.extend(
                [
                    legacy_asr / f"{mc_id}_whisper_mc.json",
                    legacy_asr / f"{mc_id.lower()}_whisper_mc.json",
                    legacy_asr / f"{chapter_id}_whisper_mc.json",
                ]
            )
        asr_path = find_first_existing(asr_candidates)
        if asr_path is None:
            warnings.append(f"No ASR JSON found for {mc_id} (checked {asr_dir}); skipped.")
            continue

        asr_data = read_json(asr_path)
        if not isinstance(asr_data, dict) or not isinstance(asr_data.get("segments"), list):
            warnings.append(f"Malformed ASR JSON {asr_path}: expected object with 'segments' list; skipped.")
            continue

        abs0_from_asr = _safe_float(asr_data.get("abs_start_sec"))
        abs0 = abs0_from_asr if abs0_from_asr is not None else meta_abs_start(m, ch_map)

        spk_path = find_first_existing(
            [
                spk_dir / f"{mc_id}_speakers.json",
                spk_dir / f"{mc_id.lower()}_speakers.json",
                spk_dir / f"{chapter_id}_speakers.json",
            ]
        )
        diar_path = find_first_existing(
            [
                spk_dir / f"{mc_id}_diarize.json",
                spk_dir / f"{mc_id.lower()}_diarize.json",
                spk_dir / f"{chapter_id}_diarize.json",
            ]
        )
        if diar_path is not None:
            try:
                diar_data = read_json(diar_path)
                if isinstance(diar_data, dict) and isinstance(diar_data.get("segments"), list):
                    diar_turns_by_mc[mc_id] = [s for s in diar_data["segments"] if isinstance(s, dict)]
            except Exception:
                pass

        utterances: list[dict[str, Any]] = []
        utt_by_idx: dict[int, dict[str, Any]] = {}
        if spk_path is not None:
            spk_data = read_json(spk_path)
            if isinstance(spk_data, dict) and isinstance(spk_data.get("utterances"), list):
                utterances = [u for u in spk_data["utterances"] if isinstance(u, dict)]
                for u in utterances:
                    u_idx = u.get("idx")
                    if isinstance(u_idx, int) and not isinstance(u_idx, bool):
                        utt_by_idx[u_idx] = u
            else:
                warnings.append(f"Malformed speakers JSON {spk_path}; treating speakers as unreviewed.")
                spk_path = None

        grp_cues = 0
        grp_locked = 0
        grp_spk_rev = 0
        grp_txt_rev = 0

        for pos, seg in enumerate(asr_data["segments"]):
            if not isinstance(seg, dict):
                continue
            ja = str(seg.get("text") or "").strip()
            if not ja:
                continue

            s0 = _safe_float(seg.get("start"), 0.0)
            s1 = _safe_float(seg.get("end"), 0.0)
            if s0 is None or s1 is None or s1 <= s0:
                continue
            rel_start = round(max(0.0, s0), 3)
            rel_end = round(max(rel_start + 0.01, s1), 3)
            abs_start = round(abs0 + rel_start, 3)
            abs_end = round(abs0 + rel_end, 3)

            raw_seg_idx = seg.get("id", seg.get("idx", pos))
            seg_idx = int(raw_seg_idx) if isinstance(raw_seg_idx, int) and not isinstance(raw_seg_idx, bool) else pos

            matched_u, multi_conflict = match_speaker_utterance(
                seg_idx,
                rel_start,
                rel_end,
                utterances,
                utt_by_idx,
                min_overlap_ratio=min_overlap_ratio,
            )

            if matched_u is not None:
                cand_name = _speaker_display_name(matched_u)
                top2_name = str(
                    matched_u.get("second_character_zh")
                    or matched_u.get("second_va")
                    or matched_u.get("top2_candidate")
                    or ""
                ).strip()
                is_overlap = bool(matched_u.get("overlap", False)) or multi_conflict
                top1_prob = round(float(_safe_float(matched_u.get("top1_prob"), 0.0) or 0.0), 4)
                top2_prob = round(float(_safe_float(matched_u.get("top2_prob"), 0.0) or 0.0), 4)
                margin = round(float(_safe_float(matched_u.get("margin"), 0.0) or 0.0), 4)
                auto_acc = _utt_auto_accepted(matched_u) and (not is_overlap) and bool(cand_name)
                speaker = cand_name if auto_acc else ""
                speaker_locked = auto_acc
                needs_speaker_review = not auto_acc
            else:
                cand_name = ""
                top2_name = ""
                is_overlap = multi_conflict
                top1_prob = 0.0
                top2_prob = 0.0
                margin = 0.0
                speaker = ""
                speaker_locked = False
                needs_speaker_review = True

            txt_reasons = detect_text_review_reasons(seg, ja, low_logprob=low_logprob)
            needs_text_review = bool(txt_reasons)

            cue: dict[str, Any] = {
                "idx": global_idx,
                "mc_local_idx": grp_cues,
                "mc_id": mc_id,
                "chapter_id": chapter_id,
                "rel_start": rel_start,
                "rel_end": rel_end,
                "abs_start": abs_start,
                "abs_end": abs_end,
                "speaker": speaker,
                "speaker_locked": speaker_locked,
                "needs_speaker_review": needs_speaker_review,
                "top1_candidate": cand_name,
                "top1_prob": top1_prob,
                "top2_candidate": top2_name,
                "top2_prob": top2_prob,
                "margin": margin,
                "overlap": is_overlap,
                "ja": ja,
                "zh": "",
                "needs_text_review": needs_text_review,
                "text_review_reasons": txt_reasons,
            }
            if "pass_diverged" in txt_reasons:
                for pk in ("pass1_text", "haas_pass1_text", "p1_text"):
                    p1_val = seg.get(pk)
                    if isinstance(p1_val, str) and p1_val.strip():
                        cue["pass1_text"] = p1_val.strip()
                        break
            segments_out.append(cue)
            global_idx += 1
            grp_cues += 1
            if speaker_locked:
                grp_locked += 1
            else:
                grp_spk_rev += 1
            if needs_text_review:
                grp_txt_rev += 1

        mc_groups_out.append(
            {
                "mc_id": mc_id,
                "chapter_id": chapter_id,
                "asr_json": _rel_display(asr_path, proj),
                "speakers_json": _rel_display(spk_path, proj),
                "cues": grp_cues,
                "speaker_locked": grp_locked,
                "needs_speaker_review": grp_spk_rev,
                "needs_text_review": grp_txt_rev,
            }
        )

    apply_contextual_speaker_suggestions(segments_out, glossary=eff_glossary, diar_turns=diar_turns_by_mc)

    concert_title = str(manifest.get("concert_title") or manifest.get("concert") or proj.name)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "concert_title": concert_title,
        "generated_by": "draft_mc_bilingual.py",
        "total_cues": len(segments_out),
        "speaker_locked_cues": sum(1 for c in segments_out if c["speaker_locked"]),
        "needs_speaker_review_cues": sum(1 for c in segments_out if c["needs_speaker_review"]),
        "suggested_speaker_cues": sum(1 for c in segments_out if (not c["speaker_locked"]) and bool(c.get("suggested_speaker"))),
        "needs_text_review_cues": sum(1 for c in segments_out if c["needs_text_review"]),
        "mc_groups": mc_groups_out,
        "segments": segments_out,
    }
    return payload, warnings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Merge mc_asr/*_whisper_mc.json and *_speakers.json into a translations/mc_bilingual.json skeleton."
    )
    ap.add_argument("--proj-dir", type=Path, required=True, help="Concert project directory on D: drive.")
    ap.add_argument(
        "--band",
        type=str,
        default=None,
        help="Optional band key/alias for contextual speaker soft suggestions (defaults to manifest.json['band']).",
    )
    ap.add_argument(
        "--mc-asr-dir",
        type=Path,
        default=None,
        help="Directory containing <mc_id>_whisper_mc.json (default: <proj>/mc_asr).",
    )
    ap.add_argument(
        "--speakers-dir",
        type=Path,
        default=None,
        help="Directory containing <mc_id>_speakers.json (default: <proj>/preview/mc_contact_sheets).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path (default: <proj>/translations/mc_bilingual.json).",
    )
    ap.add_argument(
        "--mc-ids",
        type=str,
        default=None,
        help="Optional comma-separated mc_id / chapter_id filter (e.g. ch04,ch23).",
    )
    ap.add_argument(
        "--low-logprob",
        type=float,
        default=-0.50,
        help="Flag segments with avg_logprob below this threshold for text review (default: -0.50).",
    )
    ap.add_argument(
        "--min-overlap-ratio",
        type=float,
        default=0.35,
        help="Minimum timestamp overlap ratio for speaker fallback matching (default: 0.35).",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing mc_bilingual.json even if it contains non-empty 'zh' translations.",
    )
    args = ap.parse_args(argv)

    proj = args.proj_dir.resolve()
    setup_d_drive_env(proj)

    out_path = (args.out or (proj / "translations" / "mc_bilingual.json")).resolve()
    guard_err = check_existing_translations(out_path, force=args.force)
    if guard_err is not None:
        print(f"[draft-mc] {guard_err}", file=sys.stderr, flush=True)
        return 1

    manifest, manifest_path = load_manifest(proj)
    mc_id_filter = {x.strip() for x in args.mc_ids.split(",") if x.strip()} if args.mc_ids else None

    payload, warnings = build_mc_bilingual_draft(
        proj,
        manifest,
        mc_asr_dir=args.mc_asr_dir,
        speakers_dir=args.speakers_dir,
        mc_ids=mc_id_filter,
        low_logprob=args.low_logprob,
        min_overlap_ratio=args.min_overlap_ratio,
        band=args.band,
    )
    for w in warnings:
        print(f"[draft-mc] WARN: {w}", flush=True)

    if not payload["mc_groups"]:
        print(
            f"[draft-mc] ERROR: No MC ASR files matched from {manifest_path} "
            f"(mc_asr_dir={args.mc_asr_dir or proj / 'mc_asr'}).",
            file=sys.stderr,
            flush=True,
        )
        return 1

    atomic_write_json(out_path, payload)
    print(
        f"[draft-mc] Wrote {out_path} | MCs={len(payload['mc_groups'])}, cues={payload['total_cues']}, "
        f"speaker_locked={payload['speaker_locked_cues']}, needs_speaker_review={payload['needs_speaker_review_cues']}, "
        f"needs_text_review={payload['needs_text_review_cues']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
