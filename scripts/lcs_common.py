#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared core utilities for Live Concert Subtitler scripts.

Provides zero-side-effect imports and canonical implementations for:
- D-drive / tool-root environment configuration (`setup_d_drive_env`)
- Chapter ID normalization & numeric extraction (`normalize_chapter_id`, `chapter_num_from_id`)
- Manifest discovery, loading, song predicates & metadata time helpers
- UTF-8-SIG JSON reading, atomic text/JSON writes, and SameFileError-safe atomic copies
- UTF-8 subprocess invocation (`run_subprocess_utf8`)
- Path/slug security guards (`validate_safe_slug`, `ensure_within`)
- Single-day & dual-day candidate resolution (`resolve_dual_day_candidates`, `find_first_existing`)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Sequence

TOOL_ROOT: Path = Path(os.environ.get("LCS_TOOL_ROOT") or Path(__file__).resolve().parent.parent)
LIB_ROOT: Path = TOOL_ROOT / "library"

_CH_STD_RE = re.compile(r"^(?:ch)?0*(\d+)([_-][a-z0-9_-]+)?$", re.IGNORECASE)
_CH_ALPHA_RE = re.compile(r"^ch0*(\d+)([a-z][a-z0-9_-]*)$", re.IGNORECASE)
_FIRST_INT_RE = re.compile(r"(\d+)")

_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_WIN_ILLEGAL_CHARS = set(':*?"<>|')
_WIN_RESERVED_NAMES = frozenset(
    {
        "con", "prn", "aux", "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)
_DIR_ENV_KEYS = frozenset(
    {
        "TEMP",
        "TMP",
        "TMPDIR",
        "HF_HOME",
        "UV_CACHE_DIR",
        "UV_PYTHON_INSTALL_DIR",
        "MIOPEN_USER_DB_PATH",
        "MIOPEN_CUSTOM_CACHE_DIR",
        "PIP_CACHE_DIR",
        "TORCH_HOME",
        "XDG_CACHE_HOME",
        "NUMBA_CACHE_DIR",
        "POOCH_BASE_DIR",
    }
)


def setup_d_drive_env(
    proj_dir: Path | str | None = None,
    *,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """Force-overwrite temp and cache environment variables off C: drive.

    Never uses ``os.environ.setdefault`` so inherited system ``TEMP``/``TMP``
    values pointing at ``C:\\Users\\...`` are always replaced. Creates all
    referenced directories as needed and returns the applied mapping.
    """
    proj = Path(proj_dir).resolve() if proj_dir is not None else None
    tmp_dir = (proj / "tmp") if proj is not None else (TOOL_ROOT / "tmp")
    cache_root = (proj / "cache") if proj is not None else (TOOL_ROOT / "cache")

    env_map: dict[str, str] = {
        "TEMP": str(tmp_dir),
        "TMP": str(tmp_dir),
        "TMPDIR": str(tmp_dir),
        "HF_HOME": str(TOOL_ROOT / "models" / "hf"),
        "UV_CACHE_DIR": str(TOOL_ROOT / "cache" / "uv"),
        "UV_PYTHON_INSTALL_DIR": str(TOOL_ROOT / "python"),
        "MIOPEN_USER_DB_PATH": str(TOOL_ROOT / "cache" / "miopen"),
        "MIOPEN_CUSTOM_CACHE_DIR": str(TOOL_ROOT / "cache" / "miopen"),
        "PIP_CACHE_DIR": str(cache_root / "pip"),
        "TORCH_HOME": str(cache_root / "torch"),
        "XDG_CACHE_HOME": str(cache_root / "xdg"),
        "NUMBA_CACHE_DIR": str(cache_root / "numba"),
        "POOCH_BASE_DIR": str(cache_root / "pooch"),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    }
    if extra:
        for k, v in extra.items():
            env_map[str(k)] = str(v)

    created: set[str] = set()
    for k, v in env_map.items():
        if k in _DIR_ENV_KEYS and v and v not in created:
            Path(v).mkdir(parents=True, exist_ok=True)
            created.add(v)
        os.environ[k] = v
    return env_map


def normalize_chapter_id(raw: Any) -> str:
    """Normalize chapter identifiers into canonical lowercase form.

    Examples:
        ``2`` / ``"2"`` / ``"ch2"`` -> ``"ch02"``
        ``"CH05"`` -> ``"ch05"``
        ``"ch05_a"`` / ``"CH5_A"`` -> ``"ch05_a"``
        ``"mc1"`` -> ``"mc1"``
        ``None`` / ``""`` -> ``""``
    """
    if raw is None or isinstance(raw, bool):
        return ""
    if isinstance(raw, int):
        return f"ch{raw:02d}" if raw >= 0 else str(raw)
    s = str(raw).strip()
    if not s:
        return ""
    m = _CH_STD_RE.match(s)
    if m:
        num = int(m.group(1))
        suffix = (m.group(2) or "").lower()
        return f"ch{num:02d}{suffix}"
    m2 = _CH_ALPHA_RE.match(s)
    if m2:
        num = int(m2.group(1))
        suffix = m2.group(2).lower()
        return f"ch{num:02d}{suffix}"
    return s.lower()


def chapter_num_from_id(ch_id: Any) -> int | None:
    """Safely extract the first integer from a chapter/segment identifier."""
    if ch_id is None or isinstance(ch_id, bool):
        return None
    if isinstance(ch_id, int):
        return ch_id
    m = _FIRST_INT_RE.search(str(ch_id))
    return int(m.group(1)) if m else None


def find_manifest_path(proj_dir: Path | str, explicit: Path | str | None = None) -> Path:
    """Locate ``manifest.json`` using canonical precedence.

    Precedence:
        1. ``explicit`` (returned as-is if supplied)
        2. ``proj_dir / "audio" / "manifest.json"``
        3. ``proj_dir / "manifest.json"``
    Falls back to ``proj_dir / "audio" / "manifest.json"`` if neither exists yet.
    """
    if explicit is not None:
        return Path(explicit)
    proj = Path(proj_dir)
    audio_manifest = proj / "audio" / "manifest.json"
    if audio_manifest.exists():
        return audio_manifest
    root_manifest = proj / "manifest.json"
    if root_manifest.exists():
        return root_manifest
    return audio_manifest


def load_manifest(
    proj_dir: Path | str,
    explicit: Path | str | None = None,
) -> tuple[dict[str, Any], Path]:
    """Load concert ``manifest.json`` (UTF-8-SIG) and return ``(data, path)``."""
    path = find_manifest_path(proj_dir, explicit=explicit)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in manifest {path}, got {type(data).__name__}")
    return data, path


def is_song_chapter(ch: dict[str, Any]) -> bool:
    """Canonical predicate identifying song chapters across all manifest schemas.

    Explicit ``is_song: false`` takes precedence over ``type``. Covers
    ``song``, ``song_plus_solo``, ``song_plus_mc``, ``song_plus_curtain_call``,
    ``song_plus_encore_wait``, ``encore_song``, and ``is_song: true`` while
    excluding ``mc``, ``opening_se``, ``solo``, ``curtain_call``, ``narration``,
    ``relay``, ``interlude``, ``encore_wait``, and ``non_song``.
    """
    if not isinstance(ch, dict):
        return False
    explicit = ch.get("is_song")
    if explicit is not None:
        if isinstance(explicit, bool):
            return explicit
        if isinstance(explicit, str):
            low = explicit.strip().lower()
            if low in ("false", "0", "no", ""):
                return False
            if low in ("true", "1", "yes"):
                return True
        else:
            return bool(explicit)
    ctype = str(ch.get("type") or "").strip().lower()
    if not ctype or ctype in ("non_song", "nonsong", "no_song"):
        return False
    return "song" in ctype


def _try_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool) or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def meta_abs_start_opt(
    meta: dict[str, Any],
    ch_map: dict[str, dict[str, Any]] | None = None,
) -> float | None:
    """Resolve absolute start time in seconds, returning ``None`` if absent."""
    if not isinstance(meta, dict):
        return None
    for key in ("abs_start_sec", "abs_start", "start_sec", "start"):
        v = _try_float(meta.get(key))
        if v is not None:
            return v
    if ch_map:
        raw_cid = meta.get("chapter_id") or meta.get("id") or meta.get("chapter")
        candidates: list[str] = []
        if raw_cid is not None:
            raw_s = str(raw_cid).strip()
            if raw_s:
                candidates.append(raw_s)
            norm_s = normalize_chapter_id(raw_cid)
            if norm_s and norm_s not in candidates:
                candidates.append(norm_s)
        for cid in candidates:
            ch = ch_map.get(cid)
            if isinstance(ch, dict):
                for key in ("start_sec", "abs_start_sec", "abs_start", "start"):
                    v = _try_float(ch.get(key))
                    if v is not None:
                        return v
    return None


def meta_abs_start(
    meta: dict[str, Any],
    ch_map: dict[str, dict[str, Any]] | None = None,
) -> float:
    """Resolve absolute start time in seconds, defaulting to ``0.0`` if absent."""
    v = meta_abs_start_opt(meta, ch_map=ch_map)
    return v if v is not None else 0.0


def meta_duration(meta: dict[str, Any]) -> float:
    """Resolve duration in seconds from ``duration_sec``, ``duration``, or ``end - start``."""
    if not isinstance(meta, dict):
        return 0.0
    for key in ("duration_sec", "duration"):
        v = _try_float(meta.get(key))
        if v is not None:
            return max(0.0, v)
    for start_k, end_k in (("start_sec", "end_sec"), ("abs_start_sec", "abs_end_sec"), ("start", "end")):
        s = _try_float(meta.get(start_k))
        e = _try_float(meta.get(end_k))
        if s is not None and e is not None:
            return max(0.0, e - s)
    return 0.0


def read_json(path: Path | str) -> Any:
    """Read and parse a JSON file using ``utf-8-sig`` (BOM-tolerant)."""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _temp_sibling(path: Path) -> Path:
    return path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"


def atomic_write_text(
    path: Path | str,
    text: str,
    *,
    encoding: str = "utf-8",
    newline: str | None = None,
) -> Path:
    """Atomically write text via a PID+TID temp sibling and ``os.replace``."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_sibling(dst)
    try:
        with open(tmp, "w", encoding=encoding, newline=newline) as fh:
            fh.write(text)
        os.replace(tmp, dst)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dst


def atomic_write_json(
    path: Path | str,
    data: Any,
    *,
    indent: int = 2,
    ensure_ascii: bool = False,
) -> Path:
    """Atomically serialize ``data`` as UTF-8 JSON via ``atomic_write_text``."""
    payload = json.dumps(data, indent=indent, ensure_ascii=ensure_ascii)
    return atomic_write_text(path, payload, encoding="utf-8")


def atomic_copy(src: Path | str, dst: Path | str) -> Path:
    """Atomically copy ``src`` to ``dst`` without raising ``SameFileError``."""
    src_p = Path(src)
    dst_p = Path(dst)
    if not src_p.exists():
        raise FileNotFoundError(f"Source file not found: {src_p}")
    if dst_p.exists() and os.path.normcase(str(src_p.resolve())) == os.path.normcase(str(dst_p.resolve())):
        return dst_p
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_sibling(dst_p)
    try:
        shutil.copy2(src_p, tmp)
        os.replace(tmp, dst_p)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dst_p


def run_subprocess_utf8(
    cmd: Sequence[str],
    **kwargs: Any,
) -> subprocess.CompletedProcess[Any]:
    """Run a subprocess defaulting to UTF-8 with replacement when text mode is enabled."""
    if kwargs.get("text") or kwargs.get("universal_newlines"):
        kwargs.setdefault("encoding", "utf-8")
        kwargs.setdefault("errors", "replace")
    return subprocess.run(list(cmd), **kwargs)


def validate_safe_slug(val: str, label: str = "slug") -> str:
    """Validate that ``val`` is a safe single-segment filename/slug on Windows & POSIX."""
    if not isinstance(val, str):
        raise ValueError(f"Invalid {label}: expected str, got {type(val).__name__}")
    s = val.strip()
    if not s:
        raise ValueError(f"Invalid {label}: must not be empty")
    if (
        ".." in s
        or "/" in s
        or "\\" in s
        or s.endswith(".")
        or any((ord(c) < 32 or c in _WIN_ILLEGAL_CHARS) for c in s)
        or not _SAFE_SLUG_RE.fullmatch(s)
    ):
        raise ValueError(f"Invalid {label}: {val!r}")
    stem = s.split(".", 1)[0].lower()
    if stem in _WIN_RESERVED_NAMES:
        raise ValueError(f"Invalid {label}: reserved Windows device name {val!r}")
    return s


def ensure_within(path: Path | str, root: Path | str) -> Path:
    """Resolve ``path`` and verify it remains strictly inside ``root``."""
    p = Path(path).resolve()
    r = Path(root).resolve()
    if not p.is_relative_to(r):
        raise ValueError(f"Path {p} escapes allowed root {r}")
    return p


def _expand_translation_variants(rel_p: Path) -> list[Path]:
    parts = rel_p.parts
    if not parts or parts[0].lower() != "translations":
        return []
    if len(parts) >= 2 and parts[1].lower() == "songs":
        return [Path("translations", *parts[2:])] if len(parts) > 2 else []
    return [Path("translations", "songs", *parts[1:])] if len(parts) > 1 else []


def resolve_dual_day_candidates(
    proj_dir: Path | str,
    rel_paths: Sequence[str | Path],
) -> list[Path]:
    """Build ordered candidate paths across single-day and dual-day project layouts.

    Day-local paths under ``proj_dir`` always precede shared parent paths under
    ``proj_dir.parent``. Automatically includes ``translations/songs/`` <->
    ``translations/`` counterparts while preserving caller ordering and
    deduplicating results.
    """
    proj = Path(proj_dir).resolve()
    parent = proj.parent
    roots = [proj] if parent == proj else [proj, parent]

    out: list[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        key = os.path.normcase(str(p))
        if key not in seen:
            seen.add(key)
            out.append(p)

    rel_list = [Path(r) for r in rel_paths]
    for root in roots:
        for rel_p in rel_list:
            if rel_p.is_absolute():
                _add(rel_p)
            else:
                _add(root / rel_p)
        for rel_p in rel_list:
            if not rel_p.is_absolute():
                for alt in _expand_translation_variants(rel_p):
                    _add(root / alt)
    return out


def find_first_existing(paths: Sequence[Path | str | None]) -> Path | None:
    """Return the first existing ``Path`` in ``paths``, or ``None``."""
    for p in paths:
        if p is None:
            continue
        pp = Path(p)
        if pp.exists():
            return pp
    return None


__all__ = [
    "TOOL_ROOT",
    "LIB_ROOT",
    "setup_d_drive_env",
    "normalize_chapter_id",
    "chapter_num_from_id",
    "find_manifest_path",
    "load_manifest",
    "is_song_chapter",
    "meta_abs_start_opt",
    "meta_abs_start",
    "meta_duration",
    "read_json",
    "atomic_write_text",
    "atomic_write_json",
    "atomic_copy",
    "run_subprocess_utf8",
    "validate_safe_slug",
    "ensure_within",
    "resolve_dual_day_candidates",
    "find_first_existing",
]
