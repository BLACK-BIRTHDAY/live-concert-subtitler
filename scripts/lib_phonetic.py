#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared Japanese/English phonetic normalization & Whisper hallucination filters.

Consolidates the full phonetic pipeline (SudachiPy ``SplitMode.C`` particle
readings, furigana resolution, ``嗚呼``, digit-safe numeral readings, and all 11
romaji normalization rules) plus segment-level timed phonetic tokenization and
chant-safe Whisper hallucination filtering.

Zero import-time side effects: SudachiPy, pykakasi, and jaconv are initialized
lazily on first call.
"""

from __future__ import annotations

import re
import sys
from typing import Any, Iterable, NamedTuple, Sequence

_SUDACHI_LOADED: bool = False
_SUDACHI_TOK: Any = None
_SUDACHI_MODE: Any = None
_KKS: Any = None

_CJK_RE = re.compile(r"[\u3400-\u9fff々〆ヵヶ]+")
_KANA_OR_ASCII_RE = re.compile(r"[ぁ-んァ-ヶーa-zA-Z0-9]")
# Pure ASCII letters/contractions only — digits intentionally excluded so
# SudachiPy / numeral mapping emits spoken readings ("1, 2, 3" -> "itinisan",
# "365日" -> "sanrokuituka") instead of being stripped to "".
_ASCII_WORD_RE = re.compile(r"(?=.*[A-Za-z])[A-Za-z'\-]+")
_DIGIT_RE = re.compile(r"[0-9]")
_DIGIT_KATA = {
    "0": "ゼロ",
    "1": "イチ",
    "2": "ニ",
    "3": "サン",
    "4": "ヨン",
    "5": "ゴ",
    "6": "ロク",
    "7": "ナナ",
    "8": "ハチ",
    "9": "キュウ",
}

FURIGANA_RE = re.compile(r"[\u4e00-\u9fff々]+[\(（]([ぁ-んァ-ヶーa-zA-Z]+)[\)）]")

_PUNCT_STRIP_RE = re.compile(r"[\s・、。,.\-!！?？♪★☆「」『』()（）\[\]【】\"'’‘~〜～]+")

HALLUCINATION_RE = re.compile(
    r"(?:"
    r"ご視聴|作詞・作曲|初音ミク|チャンネル登録|高評価|サブタイトル|字幕|ご覧いただき|"
    r"Thank you for watching|Thanks for watching|\bSubtitles by\b|(?<![A-Za-z])MBC(?![A-Za-z])|\bAmara\.org\b|"
    r"^\s*[\[\(（【]?\s*(?:拍手|音楽|効果音|歓声|無音|music|applause|laughter|silence)\s*[\]\)）】]?\s*$|"
    r"^\s*(?:ありがとうございました|お疲れ様でした|お疲れ様|おやすみなさい|おやすみ|"
    r"おはようございます|また会いましょう|またね|アーメン|早送り)[。、.!！?？♪\s]*$"
    r")",
    re.IGNORECASE,
)


class PhoneticChar(NamedTuple):
    """Single timed ASCII ``[a-z]`` phonetic character emitted from a segment."""

    char: str
    start: float
    end: float
    word_idx: int
    prob: float


def get_sudachi() -> tuple[Any, Any]:
    """Lazily initialize and return ``(tokenizer, SplitMode.C)``.

    Logs a one-time warning to ``sys.stderr`` and returns ``(None, None)`` if
    SudachiPy or its core dictionary cannot be loaded.
    """
    global _SUDACHI_LOADED, _SUDACHI_TOK, _SUDACHI_MODE
    if not _SUDACHI_LOADED:
        _SUDACHI_LOADED = True
        try:
            from sudachipy import dictionary as _sudachi_dict, tokenizer as _sudachi_tok

            _SUDACHI_TOK = _sudachi_dict.Dictionary(dict="core").tokenizer()
            _SUDACHI_MODE = _sudachi_tok.Tokenizer.SplitMode.C
        except Exception as exc:
            _SUDACHI_TOK = None
            _SUDACHI_MODE = None
            print(
                f"[lib_phonetic] WARNING: SudachiPy core dictionary unavailable ({exc}); "
                "falling back to pykakasi-only readings.",
                file=sys.stderr,
            )
    return _SUDACHI_TOK, _SUDACHI_MODE


def get_kakasi() -> Any:
    """Lazily initialize and return the singleton ``pykakasi.kakasi()`` converter."""
    global _KKS
    if _KKS is None:
        import pykakasi

        _KKS = pykakasi.kakasi()
    return _KKS


def _z2h(text: str) -> str:
    import jaconv

    return jaconv.z2h(text, ascii=True, digit=True, kana=False)


def _replace_digits_with_kana(text: str) -> str:
    if not _DIGIT_RE.search(text):
        return text
    return _DIGIT_RE.sub(lambda m: _DIGIT_KATA[m.group(0)], text)


def _sudachi_morpheme_reading(m: Any) -> str:
    surf = m.surface()
    pos0 = m.part_of_speech()[0]
    if pos0 in ("空白", "補助記号") or (pos0 == "記号" and not _KANA_OR_ASCII_RE.search(surf)):
        return ""
    if pos0 == "助詞":
        if surf == "は":
            return "ワ"
        if surf == "へ":
            return "エ"
        if surf == "を":
            return "オ"
    if _ASCII_WORD_RE.fullmatch(surf):
        return surf
    rf = m.reading_form()
    if rf and rf != "キゴウ" and not _CJK_RE.search(rf):
        return _replace_digits_with_kana(rf)
    return _replace_digits_with_kana(surf)


def simplify_romaji(s: str) -> str:
    """Normalize romaji/English text into canonical collapsed ASCII ``[a-z]``."""
    rom = re.sub(r"[^a-z]", "", s.lower())
    if not rom:
        return ""
    for a, b in (
        ("ph", "h"), ("th", "s"), ("ck", "k"), ("qu", "kw"), ("wh", "w"),
        ("sha", "sa"), ("shu", "su"), ("sho", "so"),
        ("cha", "ta"), ("chu", "tu"), ("cho", "to"),
        ("ja", "za"), ("ju", "zu"), ("jo", "zo"),
        ("shi", "si"), ("chi", "ti"), ("tsu", "tu"), ("dzu", "zu"), ("dz", "z"),
        ("ji", "zi"), ("fu", "hu"), ("wo", "o"),
        ("v", "b"), ("l", "r"), ("f", "h"), ("x", "ks"),
    ):
        rom = rom.replace(a, b)
    rom = re.sub(r"c(?=[eiy])", "s", rom).replace("c", "k")
    for a, b in (
        ("ou", "o"), ("oo", "o"), ("uu", "u"), ("ei", "e"),
        ("ee", "e"), ("aa", "a"), ("ii", "i"),
    ):
        rom = rom.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", rom)


def text_to_phonetic(text: str) -> str:
    """Convert Japanese/English lyric or ASR text to canonical ASCII ``[a-z]``."""
    if not text:
        return ""
    s = _z2h(text)
    s = FURIGANA_RE.sub(r"\1", s)
    s = s.replace("嗚呼", "ああ")
    kks = get_kakasi()
    suda, mode = get_sudachi()
    if suda is not None:
        kana_str = "".join(_sudachi_morpheme_reading(m) for m in suda.tokenize(s, mode))
        rom = "".join(p["hepburn"] for p in kks.convert(kana_str))
    else:
        s_num = _replace_digits_with_kana(s)
        rom = "".join(p["hepburn"] for p in kks.convert(s_num))
    return simplify_romaji(rom)


to_phonetic = text_to_phonetic
to_ph = text_to_phonetic


def _word_field(w: Any, key: str, default: Any = None) -> Any:
    if isinstance(w, dict):
        return w.get(key, default)
    return getattr(w, key, default)


def tokenize_segment_phonetics(
    seg_text: str,
    words: Sequence[Any] | None = None,
    *,
    time_offset: float = 0.0,
    max_t: float | None = None,
) -> list[PhoneticChar]:
    """Tokenize a full ASR segment with SudachiPy once and project word timings.

    Aligned with ``align_lyrics.py`` so kanji compounds and particles (``は/へ/を``)
    are analyzed in full segment context rather than broken word-by-word.

    Accepts either dict words (``{"word", "start", "end", "probability"|"prob"}``)
    or ``faster_whisper`` word objects with matching attributes.
    """
    word_list: Sequence[Any]
    if words:
        word_list = words
    elif seg_text:
        word_list = ({"word": seg_text, "start": 0.0, "end": 0.0, "probability": 0.5},)
    else:
        return []

    raw_chars: list[str] = []
    raw_t0: list[float] = []
    raw_t1: list[float] = []
    raw_wid: list[int] = []
    raw_prob: list[float] = []

    for wi, w in enumerate(word_list):
        wt = _z2h(str(_word_field(w, "word", "") or ""))
        if not wt:
            continue
        # Preserve exact 2-char length so character-to-time mapping stays 1:1.
        wt = wt.replace("嗚呼", "ああ")
        w0 = float(_word_field(w, "start", 0.0)) + time_offset
        w1 = float(_word_field(w, "end", w0)) + time_offset
        if max_t is not None:
            if w0 >= max_t:
                continue
            w1 = min(w1, max_t)
        if w1 <= w0:
            w1 = min(max_t, w0 + 0.05) if max_t is not None else (w0 + 0.05)
        dt = (w1 - w0) / len(wt)
        prob_val = _word_field(w, "probability", None)
        if prob_val is None:
            prob_val = _word_field(w, "prob", 0.5)
        p = float(prob_val)
        for ci, ch in enumerate(wt):
            raw_chars.append(ch)
            raw_t0.append(w0 + ci * dt)
            raw_t1.append(w0 + (ci + 1) * dt)
            raw_wid.append(wi)
            raw_prob.append(p)

    if not raw_chars:
        return []

    full_raw = "".join(raw_chars)
    n_raw = len(full_raw)
    kks = get_kakasi()
    suda, mode = get_sudachi()

    if suda is not None:
        token_pairs = [
            (m.surface(), _sudachi_morpheme_reading(m))
            for m in suda.tokenize(full_raw, mode)
        ]
    else:
        token_pairs = [(p["orig"], p["hepburn"]) for p in kks.convert(full_raw)]

    out: list[PhoneticChar] = []
    cursor = 0
    for orig, reading_or_hep in token_pairs:
        clen = len(orig)
        if clen == 0:
            continue
        c_start = min(cursor, n_raw - 1)
        c_end = min(cursor + clen - 1, n_raw - 1)
        cursor += clen

        if not reading_or_hep:
            continue
        if suda is not None:
            hep = "".join(p["hepburn"] for p in kks.convert(reading_or_hep))
            ph = simplify_romaji(hep)
        else:
            if _DIGIT_RE.search(reading_or_hep):
                hep = "".join(p["hepburn"] for p in kks.convert(_replace_digits_with_kana(reading_or_hep)))
                ph = simplify_romaji(hep)
            else:
                ph = simplify_romaji(reading_or_hep)
        if not ph:
            continue

        ct0 = raw_t0[c_start]
        ct1 = raw_t1[c_end]
        if ct1 <= ct0:
            ct1 = min(max_t, ct0 + 0.04) if max_t is not None else (ct0 + 0.04)
        prob_slice = raw_prob[c_start : c_end + 1]
        c_prob = sum(prob_slice) / len(prob_slice)
        c_wid = raw_wid[c_start]
        dt = (ct1 - ct0) / len(ph)
        for pi, ch in enumerate(ph):
            out.append(PhoneticChar(ch, ct0 + pi * dt, ct0 + (pi + 1) * dt, c_wid, c_prob))
    return out


def _matches_phrase_set(text: str, phrases: Iterable[str] | None, *, check_phonetic: bool = False) -> bool:
    if phrases is None:
        return False
    norm_t = _PUNCT_STRIP_RE.sub("", text).lower()
    if not norm_t:
        return False
    phrase_list = list(phrases)
    for p in phrase_list:
        if not p:
            continue
        norm_p = _PUNCT_STRIP_RE.sub("", str(p)).lower()
        if not norm_p:
            continue
        if norm_t == norm_p or norm_t in norm_p or (len(norm_p) >= 3 and norm_p in norm_t):
            return True
    if check_phonetic:
        t_ph = text_to_phonetic(text)
        if len(t_ph) >= 3:
            for p in phrase_list:
                ps = str(p or "").strip()
                if not ps:
                    continue
                p_ph = ps if ps.isascii() and ps.isalpha() and ps.islower() else text_to_phonetic(ps)
                if len(p_ph) >= 3 and (t_ph in p_ph or p_ph in t_ph):
                    return True
    return False


def is_repetitive_garbage(
    text: str,
    avg_logprob: float | None = None,
    target_phonetics: Iterable[str] | None = None,
) -> bool:
    """Detect Whisper decoder repetition loops while preserving real lyric chants.

    Protects confident segments and any repeated motif matching ``target_phonetics``.
    """
    clean = _PUNCT_STRIP_RE.sub("", text)
    if len(clean) < 16:
        return False

    matched_unit: str | None = None
    if avg_logprob is not None and avg_logprob < -1.2:
        min_len, min_extra_reps = 16, 5
    elif avg_logprob is not None and avg_logprob > -0.5:
        min_len, min_extra_reps = 36, 11
    else:
        min_len, min_extra_reps = 24, 9

    if len(clean) < min_len:
        return False

    for unit_len in (1, 2, 3, 4):
        m = re.search(rf"(.{{{unit_len}}})\1{{{min_extra_reps},}}", clean)
        if m:
            matched_unit = m.group(1)
            break
    if matched_unit is None:
        return False

    if target_phonetics is not None:
        tp_list = [str(tp) for tp in target_phonetics if tp]
        if tp_list:
            t_ph = text_to_phonetic(text)
            unit_ph = text_to_phonetic(matched_unit)
            motif = unit_ph * 3 if unit_ph else ""
            probe = t_ph[: min(len(t_ph), 8)] if len(t_ph) >= 4 else t_ph
            for tp in tp_list:
                tp_ph = tp if (tp.isascii() and tp.isalpha() and tp.islower()) else text_to_phonetic(tp)
                if not tp_ph:
                    continue
                if (probe and len(probe) >= 4 and probe in tp_ph) or (motif and len(motif) >= 3 and motif in tp_ph):
                    return False
    return True


def is_hallucination(
    text: str,
    avg_logprob: float | None = None,
    no_speech_prob: float | None = None,
    allowed_phrases: Iterable[str] | None = None,
    *,
    target_phonetics: Iterable[str] | None = None,
) -> bool:
    """Identify Whisper subtitle/outro hallucinations and decoder loops safely.

    Never strips text matching ``allowed_phrases`` (e.g., song lyrics that
    genuinely contain ``アーメン`` or ``おやすみなさい``) or valid lyric chants
    present in ``target_phonetics``.
    """
    t = (text or "").strip()
    if not t:
        return True
    if _matches_phrase_set(t, allowed_phrases, check_phonetic=False):
        return False
    if no_speech_prob is not None and no_speech_prob >= 0.90 and (avg_logprob is None or avg_logprob <= -1.0):
        return not _matches_phrase_set(t, allowed_phrases, check_phonetic=True)
    if HALLUCINATION_RE.search(t):
        if _matches_phrase_set(t, allowed_phrases, check_phonetic=True):
            return False
        if _matches_phrase_set(t, target_phonetics, check_phonetic=True):
            return False
        return True
    if is_repetitive_garbage(t, avg_logprob=avg_logprob, target_phonetics=target_phonetics or allowed_phrases):
        return True
    return False


is_hallucination_text = is_hallucination

__all__ = [
    "FURIGANA_RE",
    "HALLUCINATION_RE",
    "PhoneticChar",
    "get_sudachi",
    "get_kakasi",
    "simplify_romaji",
    "text_to_phonetic",
    "to_phonetic",
    "to_ph",
    "tokenize_segment_phonetics",
    "is_hallucination",
    "is_hallucination_text",
    "is_repetitive_garbage",
]
