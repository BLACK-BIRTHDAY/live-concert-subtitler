# Live Concert Subtitler

[简体中文](README.md) | **English** | [日本語](README.ja.md)

> **An end-to-end, acoustically verified bilingual ASS subtitling workflow & CLI toolkit for Japanese live concerts (BD / MKV).**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)

This repository provides a battle-tested engineering workflow, 25 modular Python CLI tools, and 62 unit tests built for 90–150 minute Japanese rock/band/voice-actor live concert Blu-rays—handling heavy instrumental walls, live-cut/rearranged verses, multi-speaker reverberant MC segments, spoken narrations, and encores. You can run it step-by-step from the CLI or load `SKILL.md` directly as an AI coding agent skill.

> [!NOTE]
> **Copyright & Privacy Notice**: This public repository contains only the workflow specifications, scripts, unit tests, 5 band theme/glossary templates, and voice-roster schemas. It intentionally excludes copyrighted full lyrics/LRC files, enrolled speaker voiceprint embeddings (`.npz`), and large model weights. Note that `SKILL.md` and `references/` are written primarily in Chinese.

---

## Why Not Just Run Whisper on the Whole Concert?

1. **Acoustic Divide-and-Conquer**: Loud guitar/drum walls, long intros, and audience cheering cause raw full-concert ASR to hallucinate or drift heavily. The pipeline splits chapters into:
   - **Instrumental / Opening SE / Solos**: Zero ASR (title cards only).
   - **Songs**: Vocal separation + forced phonetic alignment against known official lyrics + Stage 1.5 vocal-energy island gap recovery + 20ms RMS boundary refinement.
   - **MC Talk**: Local `Haas-ja-v1.0` (`speech.cpp`) 2-pass ASR with glossary hotwords + slice-level lazy CPU Whisper fallback on loud cheering + closed-set `ERes2NetV2` ONNX voiceprint classification with selective 3×5 contact sheets.
   - **Narration / Relay / Curtain Call**: VAD-bypassed energy slicing (preventing conservative VAD from dropping ~90% of soft lyrical narration).
2. **Phonetic Alignment for Ateji / Gikun Lyrics**: Official Japanese lyrics frequently sing different readings than written kanji (e.g., `天球 → そら`, `運命 → さだめ`). Using `sung_ja` reading overrides, `SudachiPy` (`SplitMode.C`) morphological readings, semi-global phonetic DP, 20ms vocal RMS refinement, and guitar-bleed masking (`bleed_mask`), the aligner accurately catches live cuts, extended holds, and ad-libs.
3. **Zero-Fallback Cross-Device ASS Delivery**: Windows DirectWrite silently borrows system fallback fonts to hide missing glyphs, which later render as `□□□` tofu blocks on mobile players (`mpv-android` / NeoPlayer). Every build enforces Simplified/kana/variant gates (`OpenCC t2s` + kana block), 100% bound-font `cmap` glyph coverage, font subsetting (~95% size reduction), single-file embedded `[Fonts]` `.ass` output, and fail-closed `ffmpeg` verification **without** `fontsdir`.
4. **Local-First or Hybrid Cloud Acceleration**: Runs 100% offline on local CPU (AVX-512 INT8 `faster-whisper`) + AMD iGPU ROCm / DirectML vocal separation + Vulkan `speech.cpp`, or optionally offloads heavy full-song `MelBand-RoFormer` + FP16 Whisper to Google Colab Pro via `colab_async_runner.py` (with `bootstrap || encode/upload` streaming overlap, `--task warmup`, multi-concert `--proj-dirs` batching, and automatic 3-minute circuit-breaker local fallback).

---

## End-to-End Architecture

```mermaid
flowchart LR
    P01["Phase 0.1: Search existing subtitles\n(No other stage runs before result)"] -->|"Proceed"| P02["Phase 0.2: 10s real-frame style preview + read-only prep"]
    P01 -. "Only parallel allowed (--task warmup; stop if reusing)" .-> COLAB
    P02 --> S1["Stage 1: Chapter split & acoustic scan + init_manifest"]
    S1 -->|"Songs"| COLAB["Default Colab song-pack (RoFormer + Whisper + Stage 1.5)\nor Local ROCm sep + fast_lrc_check + CPU Whisper"]
    S1 -->|"MC / Narration"| MC["Haas 2-pass + slice-level Whisper fallback\n+ ERes2NetV2 Contact Sheet + context speaker hints"]
    COLAB --> ALIGN["Stage 2: Phonetic DP + 20ms RMS + bleed_mask"]
    MC --> ALIGNMC["MC silence tightening & de-overlap"]
    ALIGN --> BUILD["Stage 3: build_ass_unified (extensible vector plugins)"]
    ALIGNMC --> BUILD
    BUILD --> EMBED["embed_fonts_ass (.ttc unpack + cmap + subset [Fonts])"]
    EMBED --> VERIFY["Stage 4: verify_ass_gates (Fail-Closed §5.1-§5.4)\n+ preview_theme_frames 9-tile visual QA"]
    VERIFY --> ARCHIVE["Stage 5: archive songs + auto-enroll voiceprints"]
```

---

## Repository Structure

```text
live-concert-subtitler/
├── SKILL.md                          # Primary workflow spec & empirical pitfall blacklist (ZH)
├── references/
│   ├── tool-commands.md              # CLI cheat-sheet, manifest schema & custom band plugin guide (ZH)
│   └── ave-mujica-exitus-case-study.md # Historical single-concert case study (ZH)
├── scripts/                          # 25 modular Python scripts
│   ├── lcs_common.py                 # Shared paths, env isolation, manifest helpers, atomic I/O
│   ├── lib_phonetic.py               # Sudachi/romaji phonetic normalization & anchored hallucination filter
│   ├── lib_rms.py                    # 16kHz audio loader, 20ms RMS envelope, guitar bleed_mask
│   ├── lib_lrc.py                    # LRC parser (multi-tag, BOM, [offset:], bilingual dedup)
│   ├── extract_and_analyze_chapters.py # Chapter extraction (RF64 >4GiB safe) & 1s acoustic profiling
│   ├── init_manifest.py              # Deterministic audio/manifest.json builder & schema validator
│   ├── separate_vocals_dml.py        # Local ROCm/DirectML vocal separation (MDX23C-HQ / RoFormer)
│   ├── fast_lrc_check.py             # ±1 FFT 20ms RMS + 3×15s probe filter for local click-track skip
│   ├── run_asr_batch.py              # Multi-worker CPU INT8 faster-whisper batch runner
│   ├── recover_asr_gaps.py           # Stage 1.5: 20ms vocal-energy island gap recovery
│   ├── transcribe_mc_local.py        # MC: Silero VAD v6.3 + Haas Vulkan0 2-pass + hybrid Whisper
│   ├── voiceprint_manager.py         # 3D-Speaker ONNX closed-set enrollment & classification
│   ├── diarize_contact_sheet.py      # Nemotron overlap detection + voiceprint-filtered Contact Sheet
│   ├── draft_mc_bilingual.py         # Merge MC ASR & voiceprints + contextual soft speaker hints
│   ├── align_lyrics.py               # Semi-global phonetic DP + 20ms RMS + live override handling
│   ├── align_mc.py                   # MC word-level dip snapping & global de-overlap
│   ├── ass_core.py                   # ASS core primitives, OpenCC gate, Rule #10 zero-origin auditor
│   ├── build_ass_unified.py          # Data-driven ASS builder (plugin registry & custom_vector)
│   ├── embed_fonts_ass.py            # .ttc unpacker, 100% cmap check, subsetting & [Fonts] embedder
│   ├── verify_ass_gates.py           # Fail-Closed §5.1–§5.4 QA gates + NO-fontsdir FFmpeg check
│   ├── preview_theme_frames.py       # 1-command style confirmation (3-tile) & QA overview (9-tile)
│   ├── run_pipeline.py               # Progress dashboard (`status`) & idempotent stage orchestrator
│   ├── colab_async_runner.py         # Async google-colab-cli wrapper (warmup/streaming/multi-proj)
│   ├── train_haas_lora_colab.py      # Optional Colab Haas-ja LoRA training & GGUF export
│   └── library_manager.py            # Song/glossary library, LRCLIB fetch, 1:1 prep & `doctor` lint
├── library/
│   ├── themes/                       # 5 static-font + vector themes (dynamic `aliases` & `custom_vector`)
│   ├── glossaries/                   # 5 band MC glossaries, nicknames & ASR homophone traps
│   ├── voices/bands.json             # Band & VA roster schema (multi-era `--lineup` support)
│   └── index.json                    # Empty template library index
└── tests/                            # 62 stdlib unittest tests (zero network/media required)
```

---

## Setup & Quick Start

### 1. Prerequisites
- **Python 3.12** (`uv` recommended)
- **FFmpeg / FFprobe** built with `libass`
- **Static fonts only** (avoid Variable Fonts under `libass`—they collapse to Thin weight on Windows DirectWrite)

### 2. Install Dependencies

```bash
git clone https://github.com/BLACK-BIRTHDAY/live-concert-subtitler.git
cd live-concert-subtitler

python -m venv venv
# Windows: venv\Scripts\activate  |  Linux/macOS: source venv/bin/activate
pip install -r requirements_venv.txt
```

- **Optional local vocal separation environment**: install `requirements_venv_rocm.txt` (`audio-separator` + ROCm/DirectML/CUDA PyTorch) in a separate venv.
- **Optional local/MC inference models** (placed under `<TOOL_ROOT>/models/` and `<TOOL_ROOT>/bin/speech/`):
  - Song ASR: `faster-whisper-large-v3-turbo` (cached under `HF_HOME`)
  - MC 2-pass ASR & diarization: [`nyosegawa/speech.cpp`](https://github.com/nyosegawa/speech.cpp) + [`Haas-ja-v1.0-GGUF`](https://huggingface.co/sakasegawa/Haas-ja-v1.0-GGUF) + [`Nemotron-3-Diarization`](https://huggingface.co/nvidia/Nemotron-3-Diarization) GGUF
  - MC closed-set voiceprint (ONNX): 3D-Speaker `ERes2NetV2` / `CAM++`
  - MC VAD: `silero_vad_v6.3.onnx`

### 3. Run Self-Checks & Unit Tests (Offline, Zero Models Required)

```bash
# Run all 62 unit tests
python -B -m unittest discover -s tests -v

# Check packages, theme fonts, glossaries, and index integrity
python -B scripts/library_manager.py doctor
```

### 4. Standard Single-Concert CLI Flow

Set `LCS_TOOL_ROOT` if running scripts from outside the repo (defaults to repo root automatically):

```bash
# 0. Phase 0.2 (only after Phase 0.1 existing-subtitle search completes): Render a 3-panel style confirmation PNG from real video frames
python -B scripts/preview_theme_frames.py --mode style --mkv "/path/to/concert.mkv" --band mygo --out "/path/to/proj/preview/style_confirm.png"

# 1. Extract chapters, profile acoustics, and initialize manifest.json
python -B scripts/run_pipeline.py --proj-dir "/path/to/proj" --mkv "/path/to/concert.mkv" --band mygo --stage ingest

# 2. Check project progress dashboard anytime
python -B scripts/run_pipeline.py --proj-dir "/path/to/proj" --stage status

# 3. Run song audio pipeline (--mode colab or --mode local), MC transcription, and alignment
python -B scripts/run_pipeline.py --proj-dir "/path/to/proj" --band mygo --mode local --stage audio
python -B scripts/run_pipeline.py --proj-dir "/path/to/proj" --band mygo --mkv "/path/to/concert.mkv" --stage mc
# (After reviewing/translating files in translations/)
python -B scripts/run_pipeline.py --proj-dir "/path/to/proj" --band mygo --stage align

# 4. Build ASS, subset & embed [Fonts], run Fail-Closed gates, and render 9-tile QA sheet
python -B scripts/run_pipeline.py --proj-dir "/path/to/proj" --band mygo --stage build-verify
python -B scripts/preview_theme_frames.py --mode verify --mkv "/path/to/concert.mkv" --ass "/path/to/proj/output/concert.ass" --out "/path/to/proj/preview/qa_verify.png"
```

---

## Adding a New Band & Custom Vector Geometry (Zero Core Edits)

No changes to `ass_core.py` or `build_ass_unified.py` are needed:
1. **Config-Only Theme**: Add `library/themes/<new_band>.json` with `"aliases"` (auto-discovered dynamically), static font mappings, styles, and declarative `"custom_vector"` `vector_specs` (automatically origin-normalized to `(0, 0)` via `ass_core.normalize_p_zero` to satisfy `libass` `\an5` centering).
2. **Custom Parametric `\p4` Plugin**: Drop `library/themes/plugins/<band>_fx.py` using `@register_divider`, `@register_speaker_badge`, or `@register_title_card` and `ass_core.normalize_p_zero`.

---

## Key Empirical Pitfalls (Summary)

- **Never enable `vad_filter=True` on singing**: drops 77%–99.7% of heavy rock/metal vocals.
- **Keep `av < 16` (`15.1.0`) with `faster-whisper`**, and never pass `word_timestamps=True` to `kotoba-whisper-v2.0-faster` (missing alignment heads).
- **Never trim `t=0.0` at chapter start** (only trim trailing applause/outros with `-t`).
- **Never use Windows Variable Fonts (`*-VF.ttf`) or raw `.ttc` collections directly in `libass`**: unpack `.ttc` indices with `TTCollection` and subset static `.ttf`s.
- **Never rely on `MarginV` for multi-layer glow subtitles**: use exact `\an2\pos(960, y)` coordinates.
- **Enforce `(0, 0)` origin (`min_x == 0 && min_y == 0`) on all non-`\an7` `\p1`/`\p4` vector drawings** (Rule #10: `libass` computes `\an5` bounding boxes from `[0, max_x] × [0, max_y]`).
- **Keep katakana ateji reading subtitles (`ー`) out of Chinese-gated styles**: route them to dedicated JP styles (`Title_Reading` / `Title_Sub_JP`).

---

## License

[MIT](LICENSE)
