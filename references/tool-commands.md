# 工具链命令与核心代码清单（Tool Commands & Snippets）

以下全部命令与代码片段均在 **Windows / PowerShell + AMD Ryzen 7 8745HS + Radeon 780M iGPU + FFmpeg 9.0.1 + Python 3.12（`uv`）+ 官方 `colab-cli v0.8.0`** 实测跑通。**Phase 0.1 强门禁**：现成字幕全网检索结果出来之前，**仅允许并行可选的 Colab 热机（`colab_async_runner.py --task warmup`，未禁用 Colab 时），严禁执行其他任何工序**（若最终采用现成字幕精修且无需分离/ASR 则立即停机）。**默认工作流（搜索出结果且用户未指定禁用 Colab 时）**：Phase 0.2 与 §5.3 用 `preview_theme_frames.py` 一键出真帧确认/QA 图，配合 `run_pipeline.py` 查看进度看板与分阶段调度；全部歌曲重算力走 `colab_async_runner.py --task song-pack --gpu-chain L4,A100 --auto-fallback`（内置 `bootstrap ∥ encode/upload` 流式 `.ready` 重叠，支持 `--task warmup`/`--reuse-session` 与 180s 熔断/中途断连自动回退本地 780M ROCm ∥ CPU；一次跑 ≥2 场联产时开跑前主动询问是否切 `--gpu-chain A100,L4` 并直接用 `--proj-dirs "$DAY1" "$DAY2"` 单会话批跑），拆轨/视觉排查/`init_manifest.py`/MC（`Haas` + 切片级 Whisper 混合回退）/`draft_mc_bilingual.py`/对齐/ASS/质检留本地。**用户明确指定不用 Colab / 纯本地时**：零网络探针直走下方纯本地 780M ROCm ∥ CPU 命令。替换路径变量（如 `$PROJ = "D:\my_live_sub"`）即可直接用于新演唱会项目。

---

## 1. D 盘永久工具库与全环境变量隔离头（保护紧缺 C 盘）

### PowerShell 会话头（每次开终端先执行）

```powershell
$TOOL_ROOT = "<TOOL_ROOT>"
$PROJ = "D:\my_live_sub"
New-Item -ItemType Directory -Force -Path "$PROJ\tmp","$PROJ\cache\pip","$PROJ\cache\torch","$PROJ\cache\xdg","$PROJ\cache\numba","$PROJ\cache\pooch" | Out-Null

$env:TEMP = "$PROJ\tmp"
$env:TMP = "$PROJ\tmp"
$env:TMPDIR = "$PROJ\tmp"
$env:UV_CACHE_DIR = "$TOOL_ROOT\cache\uv"
$env:UV_PYTHON_INSTALL_DIR = "$TOOL_ROOT\python"
$env:HF_HOME = "$TOOL_ROOT\models\hf"
$env:MIOPEN_USER_DB_PATH = "$TOOL_ROOT\cache\miopen"
$env:MIOPEN_CUSTOM_CACHE_DIR = "$TOOL_ROOT\cache\miopen"
$env:TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL = "1"
$env:PIP_CACHE_DIR = "$PROJ\cache\pip"
$env:TORCH_HOME = "$PROJ\cache\torch"
$env:XDG_CACHE_HOME = "$PROJ\cache\xdg"
$env:NUMBA_CACHE_DIR = "$PROJ\cache\numba"
$env:POOCH_BASE_DIR = "$PROJ\cache\pooch"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
```

### Python 脚本顶部（必须在 `import faster_whisper / torch / audio_separator` 之前）

> **强制覆写铁律**：Windows 下系统环境变量 `TEMP`/`TMP` 默认已指向 `C:\Users\...\AppData\Local\Temp`，**严禁使用 `os.environ.setdefault()`**（会静默失效并泄漏缓存至 C 盘），必须直接赋值覆写或直接调用共享模块 `lcs_common.setup_d_drive_env(proj_dir)`。

```python
import os
from pathlib import Path

# 推荐（工具库内脚本统一写法）：
# from lcs_common import setup_d_drive_env
# setup_d_drive_env(r"D:\my_live_sub")

# 独立临时脚本写法（必须强制覆写 os.environ[k] = v，绝不用 setdefault）：
TOOL_ROOT = r"<TOOL_ROOT>"
PROJ = r"D:\my_live_sub"
for k, v in {
    "TEMP": rf"{PROJ}\tmp",
    "TMP": rf"{PROJ}\tmp",
    "TMPDIR": rf"{PROJ}\tmp",
    "HF_HOME": rf"{TOOL_ROOT}\models\hf",
    "UV_CACHE_DIR": rf"{TOOL_ROOT}\cache\uv",
    "UV_PYTHON_INSTALL_DIR": rf"{TOOL_ROOT}\python",
    "MIOPEN_USER_DB_PATH": rf"{TOOL_ROOT}\cache\miopen",
    "MIOPEN_CUSTOM_CACHE_DIR": rf"{TOOL_ROOT}\cache\miopen",
    "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": "1",
    "PIP_CACHE_DIR": rf"{PROJ}\cache\pip",
    "TORCH_HOME": rf"{PROJ}\cache\torch",
    "XDG_CACHE_HOME": rf"{PROJ}\cache\xdg",
    "NUMBA_CACHE_DIR": rf"{PROJ}\cache\numba",
    "POOCH_BASE_DIR": rf"{PROJ}\cache\pooch",
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
}.items():
    if k not in ("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "HF_HUB_DISABLE_SYMLINKS_WARNING"):
        Path(v).mkdir(parents=True, exist_ok=True)
    os.environ[k] = v
```

---

## 2. 复用永久双隔离 Python 3.12 环境（仅换新机时才需重建）

> 本机已完整预装在 `<TOOL_ROOT>\`（含独立 Python 3.12.13、`venv`、`venv_rocm`、脱机模型、`cache\miopen` 与 `scripts\` 模板），新项目直接调用即可。

```powershell
# 直接复用现有解释器：
$PY_ASR  = "<TOOL_ROOT>\venv\Scripts\python.exe"
$PY_ROCM = "<TOOL_ROOT>\venv_rocm\Scripts\python.exe"  # 统一 ROCm 10.2 分层人声分离（MDX23C-HQ + MelBand FT2-bleedless）

# 仅换新电脑时才需按冻结清单重建：
$UV = "uv"
# venv 冻结清单含 opencc-python-reimplemented==0.1.7（已移除未用的 lyric-align）
& $UV venv "$TOOL_ROOT\venv" --python 3.12
& $UV pip install --python "$TOOL_ROOT\venv\Scripts\python.exe" -r "$TOOL_ROOT\requirements_venv.txt"

# venv_rocm 冻结清单含 audioread（防止 librosa 1.0+ 缺解码后端）与 ROCm 10.2 gfx1103
& $UV venv "$TOOL_ROOT\venv_rocm" --python 3.12
& $UV pip install --python "$TOOL_ROOT\venv_rocm\Scripts\python.exe" `
  --index "https://stable.repo.amd.com/rocm/whl-next/" --default-index "https://pypi.org/simple" `
  -r "$TOOL_ROOT\requirements_venv_rocm.txt"
# 若脱离冻结清单最小重装，务必显式带上 audioread：
# & $UV pip install --python "$TOOL_ROOT\venv_rocm\Scripts\python.exe" `
#   --index "https://stable.repo.amd.com/rocm/whl-next/" --default-index "https://pypi.org/simple" `
#   "torch[device-gfx1103]" audio-separator audioread onnxruntime-directml
```

验证原生 Windows ROCm 10.2（`gfx1103`）、工具库体检（`doctor`）与回归测试套件：

```powershell
& "$TOOL_ROOT\venv_rocm\Scripts\python.exe" -B -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 预期输出: 2.15.0+rocm10.2.0 True AMD Radeon 780M Graphics

# 一键体检（venv/venv_rocm 依赖、静态字体、library/index.json、OpenCC 简繁与孤儿 .pyc）：
& "$TOOL_ROOT\venv\Scripts\python.exe" -B "$TOOL_ROOT\scripts\library_manager.py" doctor

# 运行工具库单元测试套件（在 $TOOL_ROOT 下执行，-B 不写 __pycache__）：
Push-Location "$TOOL_ROOT"
& "$TOOL_ROOT\venv\Scripts\python.exe" -B -m unittest discover -s tests
Pop-Location
```

---

## 3. `ffprobe` 章节探查与样本精确无损拆轨

### 3.1 导出 MKV 流信息与全部章节元数据（统一落盘 `$PROJ\audio\probe.json`）

```powershell
$MKV = "<MKV>"
New-Item -ItemType Directory -Force -Path "$PROJ\audio" | Out-Null
ffprobe -v quiet -print_format json -show_format -show_streams -show_chapters "$MKV" |
  Out-File -Encoding utf8 "$PROJ\audio\probe.json"
```

### 3.1b 进度看板与分阶段编排（`run_pipeline.py`）+ 一键真帧风格确认/视觉 QA（`preview_theme_frames.py`）

```powershell
$PY_ASR  = "<TOOL_ROOT>\venv\Scripts\python.exe"
$SCRIPTS = "<TOOL_ROOT>\scripts"

# A) Phase 0.2 一键风格确认图（仅在 Phase 0.1 现成字幕搜索结果出来后执行；10s 自动抽 3 真帧：歌名卡 + 歌词分割线 + MC Speaker_Tag）
& $PY_ASR -B "$SCRIPTS\preview_theme_frames.py" --mode style --mkv "$MKV" --band mygo --proj-dir "$PROJ" --out "$PROJ\preview\style_confirm.png"

# B) §5.3 终版 1 图视觉 QA 拼图（严格不传 fontsdir，自动覆盖最多 9 类活跃事件并扫 Parsed_ass 回退告警）
& $PY_ASR -B "$SCRIPTS\preview_theme_frames.py" --mode verify --mkv "$MKV" --ass "<FINAL_ASS>" --proj-dir "$PROJ" --out "$PROJ\preview\qa_verify.png"

# C) 项目进度看板（exact done/total 计数 + [PASS]/[TODO]/[MISSING] + 下一步推荐命令）
& $PY_ASR -B "$SCRIPTS\run_pipeline.py" --proj-dir "$PROJ" --stage status

# D) 幂等分阶段编排（支持 --dry-run 仅打印计划命令不执行）
& $PY_ASR -B "$SCRIPTS\run_pipeline.py" --proj-dir "$PROJ" --mkv "$MKV" --band mygo --stage ingest --dry-run
& $PY_ASR -B "$SCRIPTS\run_pipeline.py" --proj-dir "$PROJ" --mkv "$MKV" --band mygo --stage ingest
& $PY_ASR -B "$SCRIPTS\run_pipeline.py" --proj-dir "$PROJ" --stage audio --mode colab --gpu-chain L4,A100
#   若已预热 Colab 会话，附加 --session <id> 自动携带 --reuse-session；纯本地跑传 --mode local：
# & $PY_ASR -B "$SCRIPTS\run_pipeline.py" --proj-dir "$PROJ" --stage audio --mode colab --session lcs-warm-12345
# & $PY_ASR -B "$SCRIPTS\run_pipeline.py" --proj-dir "$PROJ" --stage audio --mode local
& $PY_ASR -B "$SCRIPTS\run_pipeline.py" --proj-dir "$PROJ" --mkv "$MKV" --band mygo --stage mc
& $PY_ASR -B "$SCRIPTS\run_pipeline.py" --proj-dir "$PROJ" --stage align
& $PY_ASR -B "$SCRIPTS\run_pipeline.py" --proj-dir "$PROJ" --mkv "$MKV" --band mygo --out-ass "<FINAL_ASS>" --stage build-verify
#   完工归档（自动归档新曲/词表进 library/，且当 align/mc_aligned.json + 音频源存在时自动串联 voiceprint_manager.py enroll --append）：
& $PY_ASR -B "$SCRIPTS\run_pipeline.py" --proj-dir "$PROJ" --mkv "$MKV" --band mygo --stage archive
```

### 3.2 智能无损拆轨、`manifest.json` 合成与端到端主流程命令

```powershell
$PY_ASR  = "<TOOL_ROOT>\venv\Scripts\python.exe"
$PY_ROCM = "<TOOL_ROOT>\venv_rocm\Scripts\python.exe"
$SCRIPTS = "<TOOL_ROOT>\scripts"

# 1) 智能拆轨 + 1s 声学分析（默认读写 $PROJ\audio\probe.json，输出 audio/chapter_audio_structure.json）
& $PY_ASR -B "$SCRIPTS\extract_and_analyze_chapters.py" --mkv "$MKV" --proj-dir "$PROJ" --workers 6 --priority-first 4

# 1b) 确定性合成并校验规范 manifest.json（合并 audio/probe.json + chapter_audio_structure.json + 可选 research/setlist.json）
& $PY_ASR -B "$SCRIPTS\init_manifest.py" --proj-dir "$PROJ" --band mygo --concert-title "MyGO!!!!! LIVE"
#   手工微调 tail_trim_sec / noisy / use_vad 后可独立复检 Schema（不合法直接退出非零）：
& $PY_ASR -B "$SCRIPTS\init_manifest.py" --proj-dir "$PROJ" --validate-only

# 2) 曲库体检 / 查询 / 导出 / 新曲 LRC 抓取与 1:1 校验生成 / 完工归档（永久曲库 <TOOL_ROOT>\library\）
& $PY_ASR -B "$SCRIPTS\library_manager.py" doctor
& $PY_ASR -B "$SCRIPTS\library_manager.py" lookup --band mygo --list
& $PY_ASR -B "$SCRIPTS\library_manager.py" export --band mygo --slug line --chapter ch21 --proj-dir "$PROJ"
#   未入库新曲：批量从 LRCLIB 抓取带时间戳 .lrc 至 $PROJ\research\lrc\（按时长容差选最接近候选，跳过已有 LRC）：
& $PY_ASR -B "$SCRIPTS\library_manager.py" fetch-lrc --proj-dir "$PROJ" --band mygo --duration-tol 15.0
#   未入库新曲：严格 1:1 校验 JA/ZH 行数 + OpenCC 简体/假名检查（--strict 不合规直接退非零）并原子产出 translations/[songs/]chXX_bilingual.json + align_ja/chXX.txt（自动跳过 sfx 行）：
& $PY_ASR -B "$SCRIPTS\library_manager.py" prepare-song --proj-dir "$PROJ" --chapter ch02 --title "迷路日々" --lyrics-ja "$PROJ\research\ch02_ja.txt" --lyrics-zh "$PROJ\research\ch02_zh.txt" --band mygo --strict
#   双日联产共享曲库可追加 --dual-day-songs 写入 translations/songs/ch02_bilingual.json
# 终版验收后反哺入库（自动保留 reading 等录音室元数据）：
& $PY_ASR -B "$SCRIPTS\library_manager.py" archive --proj-dir "$PROJ" --band mygo

# 3A) 【默认主力 · 用户未指定不用 Colab】Colab Pro 歌曲整包卸载
#   内置自动 `bootstrap ∥ encode/upload` 流式 `.ready` 队列重叠（t=0 立刻并发远端装包/预拉模型与本地 44.1kHz 16-bit FLAC 预裁上传，零上传空烧）；
#   远端全曲 MelBand-RoFormer ov=2 + CUDA FP16 Whisper + Stage 1.5 -> 逐首原子回传 align/asr/*_asr.json + vocals_16k/*_vocals.wav；L4->A100 180s 熔断/中途断连自动回退本地全套
& $PY_ASR -B "$SCRIPTS\colab_async_runner.py" --task song-pack --gpu-chain L4,A100 --proj-dir "$PROJ" --timeout-provision-sec 180 --auto-fallback
#   [可选预热 · Phase 0.1 唯一允许与现成字幕搜索并行的工序] 搜现成字幕的同时启动 VM 预热 + 远端空闲看门狗（--idle-timeout-sec 600 防空烧，退出 0 后将 session 与 colab_home 写入 warm_session.json；搜索结果出来前严禁执行其他任何工序）：
# & $PY_ASR -B "$SCRIPTS\colab_async_runner.py" --task warmup --gpu-chain L4,A100 --idle-timeout-sec 600
#   若 Phase 0.1 命中现成字幕且用户选直接复用精修（跳过分离/ASR），立即用 warm_session.json 中的 colab_home 停机止损：
# $warm = Get-Content "$TOOL_ROOT\tmp\colab_runner\warm_session.json" | ConvertFrom-Json; try { $oldUP,$oldH = $env:USERPROFILE,$env:HOME; $env:USERPROFILE = $env:HOME = $warm.colab_home; colab stop -s $warm.session } finally { $env:USERPROFILE,$env:HOME = $oldUP,$oldH }
#   若确认自制，拆轨完成后秒接预热会话（自动解除看门狗并跳过已完成的 bootstrap；若会话失效则干净回退 provision_chain）：
# & $PY_ASR -B "$SCRIPTS\colab_async_runner.py" --task song-pack --proj-dir "$PROJ" --session <id> --reuse-session --auto-fallback
#   [多场联产] 一次跑 >=2 场经用户确认后切 A100,L4 并直接用 --proj-dirs 单会话共享批跑（自动按场原子落盘与按场回退）：
# & $PY_ASR -B "$SCRIPTS\colab_async_runner.py" --task song-pack --proj-dirs "$DAY1" "$DAY2" --gpu-chain A100,L4 --auto-fallback
#   含极轻耳语/清唱曲可追加 --raw-chapters ch06 顺手产出 ch06_raw_asr.json

# 3B) 【纯本地模式 · 用户指定不用 Colab / 离线跑时零探针直走】780M ROCm 10.2 分层分离（必选产出 vocals_16k）+ 定拍曲快筛 + CPU 2×4T ASR + 参数化 Stage 1.5
#   注：契约 4A — vocals_16k 始终必选；fast_lrc_check.py 仅跳过全首 CPU Whisper 与 Stage 1.5（含 Gate 4 吉他 bleed_mask），绝不跳过人声分离；
#   run_asr_batch.py 默认 --out-dir 已统一为 $PROJ\align\asr。
# & $PY_ROCM -B "$SCRIPTS\separate_vocals_dml.py" --proj-dir "$PROJ" --tier fast
# & $PY_ASR  -B "$SCRIPTS\fast_lrc_check.py" --proj-dir "$PROJ" --cpu-threads 4
# & $PY_ASR  -B "$SCRIPTS\run_asr_batch.py" --proj-dir "$PROJ" --workers 2 --cpu-threads 4 --fast-lrc-report "$PROJ\align\fast_lrc_report.json"
# & $PY_ASR  -B "$SCRIPTS\recover_asr_gaps.py" --proj-dir "$PROJ"
#   纯本地极少数重金属难曲按需点名切 ROCm surgical 档 MelBand-RoFormer (ov=2, ~1.91x RT):
# & $PY_ROCM -B "$SCRIPTS\separate_vocals_dml.py" --proj-dir "$PROJ" --tier surgical --chapters ch13 --force

# 4) 纯本地 MC / 朗读转写（默认 --engine auto --hybrid-whisper-fallback：780M Vulkan0 Stock Haas-ja-v1.0 双遍 --timestamps + --keywords ~33x RT + Silero VAD v6.3 <=10s 切段 + 掌声过滤；
#    强欢呼导致 dur>=3.0s 活跃人声切片空/稀疏输出时自动按需懒加载 CPU faster-whisper 仅补跑异常切片，在 mc_review_list.txt 标注 [HYBRID_WHISPER]；narration/relay/curtain_call 免 VAD；noisy:true MC 自动优先 vocals_16k）
& $PY_ASR -B "$SCRIPTS\transcribe_mc_local.py" --proj-dir "$PROJ" --cpu-threads 8 --skip-existing
#   按需关闭切片级混合回退（传 --no-hybrid-whisper-fallback），或对整章极强持续欢呼安可段切纯 Whisper：
# & $PY_ASR -B "$SCRIPTS\transcribe_mc_local.py" --proj-dir "$PROJ" --no-hybrid-whisper-fallback --cpu-threads 8
# & $PY_ASR -B "$SCRIPTS\transcribe_mc_local.py" --proj-dir "$PROJ" --chapters ch23 --engine whisper --cpu-threads 8
# 4b) Nemotron-3-Diarization + ERes2NetV2 闭集声纹选择性 3×5 Contact Sheet（自动锁定 ~60-64% 发言 @ 96-98.4% 精度，复核帧直降 -60%；冷启动乐队自动回退纯 Nemotron）
& $PY_ASR -B "$SCRIPTS\diarize_contact_sheet.py" --proj-dir "$PROJ" --mkv "$MKV" --band mygo
# 4c) 确定性合并 mc_asr/*_whisper_mc.json + preview/mc_contact_sheets/*_speakers.json 生成 translations/mc_bilingual.json 骨架
#   自动填入已锁定 speaker（严守 0.85/0.30 声纹硬锁），同时为未锁定句附加只读软建议字段 suggested_speaker / excluded_speakers / suggestion_reason（self_intro / addressed:<name>->top2 / short_gap_continuity，绝不篡改 speaker="" 或 speaker_locked）；已有非空 zh 译文默认拒绝覆写，需 --force
& $PY_ASR -B "$SCRIPTS\draft_mc_bilingual.py" --proj-dir "$PROJ" --band mygo

# 5) 通用 Stage 2 歌曲/MC 对齐（含重型摇滚吉他串音门控 + 短呼号尾音保护 + 双日布局回退）
& $PY_ASR -B "$SCRIPTS\align_lyrics.py" --proj-dir "$PROJ"
& $PY_ASR -B "$SCRIPTS\align_mc.py" --proj-dir "$PROJ"

# 6) 统一乐队 ASS 构建（支持内置 5 乐队 + 动态发现任意 library/themes/<band>.json 别名）+ 单文件内嵌 [Fonts] + Fail-Closed 独立硬门禁验收
& $PY_ASR -B "$SCRIPTS\build_ass_unified.py" --band mygo --proj-dir "$PROJ" --out-ass "$PROJ\output\concert_raw.ass"
#   embed_fonts_ass.py 必须显式传 --theme（拒绝已含 [Fonts] 的输入），省略 --verify-ts 时自动采样覆盖全部内嵌字面：
& $PY_ASR -B "$SCRIPTS\embed_fonts_ass.py" --theme mygo --src-ass "$PROJ\output\concert_raw.ass" --out-ass "<FINAL_ASS>" --verify-ffmpeg --video "$MKV"
#   独立 Verifier 终检（默认 Fail-Closed：传 --proj-dir 完整跑 §5.1 同轨重叠/章节边界/OpenCC 简体/R10 + §5.2 20ms 人声 RMS 与禁区 + §5.3 无 fontsdir 脱机解码 + §5.4 多字面 cmap；省略 --verify-ts / --centroid-ts 自动从 ASS 事件采样）：
& $PY_ASR -B "$SCRIPTS\verify_ass_gates.py" --ass "<FINAL_ASS>" --proj-dir "$PROJ" --video "$MKV"
#   仅做局部格式/字体快速预检（跳过 §5.2 声学审计）时必须显式传 --allow-skip：
# & $PY_ASR -B "$SCRIPTS\verify_ass_gates.py" --ass "<FINAL_ASS>" --allow-skip
```

### 3.3 MC 闭集声纹库与选择性 Contact Sheet 核验（`voiceprint_manager.py` + `diarize_contact_sheet.py`）

```powershell
# 1) 查看 5 乐队（mygo|raise_a_suilen|ave_mujica|roselia|togenashi_togeari）声纹建库与阵容状态：
& $PY_ASR "$SCRIPTS\voiceprint_manager.py" roster --band mygo
& $PY_ASR "$SCRIPTS\voiceprint_manager.py" roster --band roselia --lineup current
& $PY_ASR "$SCRIPTS\voiceprint_manager.py" roster --band togenashi_togeari --lineup 3member

# 2) 推荐：Nemotron 重叠段检测 + ERes2NetV2 闭集声纹（0.85/0.30 & >=1.0s）自动输出 <mc_id>_speakers.json，仅对不确定/重叠发言拼 3×5 Contact Sheet（-60% 看图量）；冷启动乐队自动优雅回退纯 Nemotron
& $PY_ASR "$SCRIPTS\diarize_contact_sheet.py" --proj-dir "$PROJ" --mkv "$MKV" --band mygo --chapters ch04,ch23
#   多阵容乐队可传 --lineup（如 roselia: current/gen1/transition_2018；togenashi_togeari: 5member/3member）：
# & $PY_ASR "$SCRIPTS\diarize_contact_sheet.py" --proj-dir "$PROJ" --mkv "$MKV" --band togenashi_togeari --lineup 3member

# 3) 首场冷启动乐队完成人工核验后，用最终校验过的 mc_aligned.json（或 --ass）反哺注册 VA 级闭集声纹（永久写入 library\voices\va\<va_id>.npz）：
#    推荐同时传 --manifest "$PROJ\audio\manifest.json"（或 --wav-dir "$PROJ\audio\chapters_16k"）；若省略 --manifest 但 mc_aligned.json 含 abs_start/abs_end，亦可直接从 --mkv 回退切片。
& $PY_ASR -B "$SCRIPTS\voiceprint_manager.py" enroll --band roselia --lineup current --mc-aligned "$PROJ\align\mc_aligned.json" --manifest "$PROJ\audio\manifest.json" --mkv "$MKV" --append

# 4) 离线 Colab Pro 任意脚本异步调度（如 LoRA 微调 / 模型转换，3 分钟熔断 exit 42，自动分片上传下载 + 完工自动释放 VM）：
# & $PY_ASR -B "$SCRIPTS\colab_async_runner.py" --task script --gpu L4 --script "$SCRIPTS\train_haas_lora_colab.py" --upload "D:\tmp\dataset.tar.gz:/content/work/live_mc_dataset.tar.gz" --download "/content/work/out/Haas-616M-ja-v1.0-live-mc-Q8_0.gguf:<TOOL_ROOT>\models\gguf\Haas-616M-ja-v1.0-live-mc-Q8_0.gguf" --script-args --epochs 5 --batch-size 12

# 5) 兜底（纯固定间隔盲抽，不依赖音频）：
ffmpeg -hide_banner -loglevel error -y -ss 01:20:00 -t 180 -i "$MKV" `
  -vf "fps=1/12,scale=480:-1,drawtext=text='%{pts\:hms}':x=10:y=10:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.65,tile=3x5" `
  -frames:v 1 "$PROJ\tmp\mc_contact_sheet_01.jpg"
```

### 3.4 `manifest.json` 规范 Schema 参考（Canonical Schema Reference）

所有流水线脚本通过 `lcs_common.load_manifest()` 统一优先读取 **`<proj>/audio/manifest.json`**（其次回退 `<proj>/manifest.json`），并由 `init_manifest.py` 确定性合成与校验（`schema_version: 1`）：

| 层级 | 字段 | 类型 / 约束 | 说明 |
|---|---|---|---|
| 顶层 | `schema_version` | `int` (`1`) | 规范版本号 |
| 顶层 | `band` / `concert_title` | `str` | 乐队键名与演出标题（同步写入兼容键 `concert`） |
| 顶层 | `master_duration_sec` | `float > 0` | 来自 `audio/probe.json` `format.duration` 的精确总时长（秒） |
| 顶层 | `source_mkv` | `str` | 源视频路径（若已知） |
| `chapters[]` | `chapter_id` / `title` / `slug` | `str` | 规范小写章节 ID（如 `ch02`，全表唯一）、标题与曲库 slug |
| `chapters[]` | `type` / `is_song` | `str` / `bool` | `song` / `song_plus_solo` / `song_plus_mc` / `song_plus_curtain_call` / `song_plus_encore_wait` / `encore_song` / `mc` / `narration` / `relay` / `curtain_call` / `opening_se` / `solo` / `interlude` / `encore_wait` / `non_song`；`is_song: false` 优先级高于 `type` |
| `chapters[]` | `start_sec` / `end_sec` / `duration_sec` | `float` | 严格单调递增且 `duration_sec > 0`、`end_sec <= master_duration_sec` |
| `chapters[]` | `tail_trim_sec` | `float \| null` | 可选：仅裁章节**末尾**纯掌声/独奏（严格 `0 < tail_trim_sec <= duration_sec`，`t=0.0` 绝不裁剪） |
| `chapters[]` | `noisy` / `use_vad` | `bool` | `noisy: true` 触发对该 MC 先跑 780M ROCm 分离并优先用 `vocals_16k` 转写；`use_vad` 可覆盖按 `type` 推导的 VAD 开关 |
| `chapters[]` | `lrc_file` / `wav_16k_path` | `str \| null` | 可选 LRC 文件名/相对路径与 16kHz 单声道 WAV 相对路径 |
| `mc_segments[]` | `mc_id` / `chapter_id` | `str` | 全局唯一 `mc_id`（支持单章同 ID 或章内拆段子 ID）及所属 `chapter_id` |
| `mc_segments[]` | `abs_start_sec` / `abs_end_sec` / `duration_sec` | `float` | 相对整场 MKV 的绝对起止时间与时长（`duration_sec > 0`） |
| `mc_segments[]` | `type` / `noisy` / `use_vad` / `wav_16k_path` | `str` / `bool` / `str` | 自动为 `mc`（`use_vad: true`）与 `narration`/`relay`/`curtain_call`（`use_vad: false`）填充 |

```json
{
  "schema_version": 1,
  "band": "mygo",
  "concert_title": "MyGO!!!!! LIVE 2026",
  "master_duration_sec": 6546.875,
  "source_mkv": "D:\\视频\\concert.mkv",
  "chapters": [
    {
      "chapter": 2, "chapter_id": "ch02", "id": "ch02",
      "title": "迷路日々", "slug": "meiro_hibi_melody",
      "type": "song", "is_song": true,
      "start_sec": 179.805, "end_sec": 392.892, "duration_sec": 213.087,
      "tail_trim_sec": null, "noisy": false,
      "lrc_file": "meiro_hibi_melody.lrc",
      "wav_16k_path": "audio/chapters_16k/ch02.wav"
    }
  ],
  "mc_segments": [
    {
      "mc_id": "ch04", "chapter_id": "ch04", "label": "MC 1",
      "abs_start_sec": 652.36, "abs_end_sec": 1027.902, "duration_sec": 375.542,
      "offset_in_chapter_sec": 0.0, "type": "mc",
      "noisy": false, "use_vad": true, "wav_16k_path": "audio/chapters_16k/ch04.wav"
    }
  ]
}
```

---

## 4. 本地 AMD 780M 原生 ROCm 10.2 分层人声分离（纯本地模式 & 熔断回退核心片段）

`separate_vocals_dml.py` 默认使用原生 ROCm 10.2（`--tier fast` 走 `MDX23C-8KFFT-InstVoc_HQ.ckpt` `ov=1` ~7.2–8.35× RT；`--tier surgical` 走 `mel_band_roformer_kim_ft2_bleedless_unwa.ckpt` `ov=2` ~1.91× RT；已淘汰老旧 `Kim_Vocal_2.onnx` 与 DirectML）。**必须开 `use_autocast=True` 并锁定 `MIOPEN_USER_DB_PATH`**（见 §1），只裁末尾纯掌声（**绝不裁 `t=0.0` 开头**），通过 `os.replace()` 原子落盘供 CPU ASR 消费者并行读取：

```python
import os, subprocess
from pathlib import Path
from audio_separator.separator import Separator

# 仅裁结尾纯掌声/器乐独奏（单位秒），严格保持 t=0.0 不变
TAIL_TRIMS = {"ch05": 262.0, "ch08": 255.0, "ch11": 255.0, "ch12": 350.0, "ch18": 372.0}

sep = Separator(
    model_file_dir=r"<TOOL_ROOT>\models\audio_separator",
    output_dir=r"D:\my_live_sub\tmp\sep_work",
    output_format="WAV",
    output_single_stem="Vocals",
    use_autocast=True,          # 必开！FP16 复用已编译 MIOpen 缓存，避免 FP32 JIT 卡死
    use_soundfile=True,
    mdxc_params={"segment_size": 256, "override_model_segment_size": False, "batch_size": 4, "overlap": 1},
)
sep.load_model(model_filename="MDX23C-8KFFT-InstVoc_HQ.ckpt")

def separate_one(ch: str, src_flac: Path, out_wav: Path, tmp_dir: Path) -> None:
    sep_in = src_flac
    trim_wav = None
    if ch in TAIL_TRIMS:
        trim_wav = tmp_dir / f"{ch}_trim.wav"
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-i", str(src_flac), "-t", f"{TAIL_TRIMS[ch]:.3f}", "-c:a", "pcm_s24le", str(trim_wav)],
            check=True,
        )
        sep_in = trim_wav

    voc_48k = Path(sep.separate(str(sep_in))[0])
    if not voc_48k.is_absolute():
        voc_48k = tmp_dir / voc_48k
    if trim_wav:
        trim_wav.unlink(missing_ok=True)

    tmp_16k = tmp_dir / f"{ch}_vocals.tmp.wav"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-i", str(voc_48k), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(tmp_16k)],
        check=True,
    )
    voc_48k.unlink(missing_ok=True)
    os.replace(tmp_16k, out_wav)  # 原子落盘，消费者不会读到半成品
```

---

## 5. `faster-whisper` CPU INT8 安全转录参数（实测稳健并发模式）

> **强制参数**：`vad_filter=False`（开 VAD 会丢 77%–99.7% 歌声！）、`beam_size=5`（实测 `beam_size=1` 在难唱歌曲上反而触发更多温度回退更慢）、`word_timestamps=True`、`condition_on_previous_text=False`（防循环幻觉）、禁用 `kotoba-whisper-v2.0-faster`。
> **提速技巧**：8 核 16 线程 Zen4 用 **2 个独立进程并发处理不同章节（各 `cpu_threads=4`, `beam_size=5`）**，稳定吃满多核而不牺牲准确度。

```python
import time
import soundfile as sf
from faster_whisper import WhisperModel

model = WhisperModel(
    "large-v3-turbo",
    device="cpu",
    compute_type="int8",
    cpu_threads=4,          # 双进程并发时各占 4 核（单进程时用 8）
    num_workers=1,
    local_files_only=True,  # 直接脱机秒载 <TOOL_ROOT>\models\hf
)

def wait_until_wav_ready(path: str, timeout_sec: int = 300) -> bool:
    waited = 0.0
    while waited < timeout_sec:
        try:
            info = sf.info(path)
            if info.frames > 0 and info.samplerate > 0:
                return True
        except Exception:
            pass
        time.sleep(2.0)
        waited += 2.0
    return False

segs_iter, info = model.transcribe(
    r"D:\my_live_sub\audio\vocals_16k\ch02_vocals.wav",
    language="ja",
    beam_size=5,                      # 保持 5（实测 beam_size=1 在难唱曲更慢）
    vad_filter=False,                 # 唱歌严禁 True
    word_timestamps=True,
    condition_on_previous_text=False, # 阻止长前奏/重复段落雪崩幻觉
)
```

> **定拍曲快速筛选提示（纯本地模式 · 契约 4A）**：`vocals_16k/chXX_vocals.wav` 始终是必选前提（780M ROCm `fast` 仅 ~27s/首；缺失时直接判定 `fast_lrc_eligible=False, reason="missing_vocals_wav"`，绝不跳过 Gate 4）。`fast_lrc_check.py` 已放宽总时长差限制（默认 `<=120s`），先用 5ms `±1` FFT 20ms RMS 互相关全局搜索偏移（兼容砍前奏/加长尾奏的 Click 轨曲），再沿粗偏移切前/中/后三段 15s 跑高速 ASR 取窗内多行偏移中位数去抖；仅当 3/3 命中、偏移离散 `spread <= 0.60s`（`std <= 0.30s`）、平移不越界且起止人声 RMS 完整（Gate 4 同步加载 `chapters_16k/chXX.wav` 计算吉他 `bleed_mask` 防器乐 Solo 误拒，确认外部无 `>=8s` 额外人声块）时放行。命中曲目由 `run_asr_batch.py --fast-lrc-report` **仅跳过全首 CPU Whisper 与 Stage 1.5（绝不跳过人声分离）**，下游 `align_lyrics.py` 自动读取 `align/fast_lrc_report.json` 执行 LRC 平移 + 20ms 分离人声 RMS 边界精修与声学自检。

---

## 6. 20ms 人声 RMS 包络与整句音素归一化核心片段

### 6.1 向量化 20ms RMS 计算（用于 Stage 1.5 孤岛补扫与 Verifier 声学质检）

```python
import numpy as np
import soundfile as sf

def compute_rms_db(wav_path: str, hop_sec: float = 0.02, win_sec: float = 0.04):
    y, sr = sf.read(wav_path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    hop, win = max(1, int(round(sr * hop_sec))), max(1, int(round(sr * win_sec)))
    n_frames = max(1, (len(y) - win) // hop + 1)
    cs = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
    starts = np.arange(n_frames) * hop
    ends = np.minimum(starts + win, len(y))
    rms_db = 10.0 * np.log10((cs[ends] - cs[starts]) / np.maximum(1, ends - starts) + 1e-12)
    times = (starts + win * 0.5) / sr
    return times, rms_db

# 单条歌词质检判据示例：
# sl = rms_db[(times >= rel_start) & (times <= rel_end)]
# silent_ratio = float(np.mean(sl < -45.0))   # >0.60 且 p90 < -40 dBFS => 疑似死寂幻觉行
```

### 6.2 `SudachiPy 0.7 + SudachiDict-core 20261015` 音素归一化（`pykakasi` 转罗马音 + 支持 `sung_ja` 义训替换）

> 工具库内脚本直接调用共享模块 `from lib_phonetic import text_to_phonetic`（零导入副作用，含数字安全读音 `"1, 2, 3" -> "itinisan"` / `"365日"` 与全部 11 条罗马音同化规则）；独立脚本参考实现如下：

```python
import re, jaconv, pykakasi
from sudachipy import dictionary as sudachi_dict, tokenizer as sudachi_tok

_KKS = pykakasi.kakasi()
_SUDACHI = sudachi_dict.Dictionary(dict="core").tokenizer()
_SUDACHI_MODE = sudachi_tok.Tokenizer.SplitMode.C
_CJK_RE = re.compile(r"[\u3400-\u9fff々〆ヵヶ]+")
_KANA_OR_ASCII_RE = re.compile(r"[ぁ-んァ-ヶーa-zA-Z0-9]")
# 仅匹配含拉丁字母的词，避免把纯数字截断为 ""（让 Sudachi / 数字映射吐出读音）
_ASCII_WORD_RE = re.compile(r"(?=.*[A-Za-z])[A-Za-z'\-]+")
_DIGIT_RE = re.compile(r"[0-9]")
_DIGIT_KATA = {"0": "ゼロ", "1": "イチ", "2": "ニ", "3": "サン", "4": "ヨン",
               "5": "ゴ", "6": "ロク", "7": "ナナ", "8": "ハチ", "9": "キュウ"}

def simplify_romaji(rom: str) -> str:
    rom = re.sub(r"[^a-z]", "", rom.lower())
    for a, b in [
        ("ph", "h"), ("th", "s"), ("ck", "k"), ("qu", "kw"), ("wh", "w"),
        ("sha", "sa"), ("shu", "su"), ("sho", "so"),
        ("cha", "ta"), ("chu", "tu"), ("cho", "to"),
        ("ja", "za"), ("ju", "zu"), ("jo", "zo"),
        ("shi", "si"), ("chi", "ti"), ("tsu", "tu"), ("dzu", "zu"), ("dz", "z"),
        ("ji", "zi"), ("fu", "hu"), ("wo", "o"),
        ("v", "b"), ("l", "r"), ("f", "h"), ("x", "ks"),
    ]:
        rom = rom.replace(a, b)
    rom = re.sub(r"c(?=[eiy])", "s", rom).replace("c", "k")
    for a, b in [("ou", "o"), ("oo", "o"), ("uu", "u"), ("ei", "e"), ("ee", "e"), ("aa", "a"), ("ii", "i")]:
        rom = rom.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", rom)

def to_phonetic(text: str) -> str:
    s = jaconv.z2h(text, ascii=True, digit=True, kana=False)
    parts = []
    for m in _SUDACHI.tokenize(s, _SUDACHI_MODE):
        surf, pos0 = m.surface(), m.part_of_speech()[0]
        if pos0 in ("空白", "補助記号") or (pos0 == "記号" and not _KANA_OR_ASCII_RE.search(surf)):
            continue
        if pos0 == "助詞" and surf in ("は", "へ", "を"):
            parts.append({"は": "ワ", "へ": "エ", "を": "オ"}[surf])
            continue
        if _ASCII_WORD_RE.fullmatch(surf):
            parts.append(surf)
            continue
        rf = m.reading_form()
        tok = rf if (rf and rf != "キゴウ" and not _CJK_RE.search(rf)) else surf
        if _DIGIT_RE.search(tok):
            tok = _DIGIT_RE.sub(lambda dm: _DIGIT_KATA[dm.group(0)], tok)
        parts.append(tok)
    return simplify_romaji("".join(p["hepburn"] for p in _KKS.convert("".join(parts))))
```

---

## 7. `ffmpeg` 真帧渲染与 0 回退校验（内嵌 `[Fonts]` 脱机直出）

> Windows 下 `libass` 滤镜路径中的 `\` 需改为 `/`，盘符冒号 `:` 需转义为 `\:`。最终交付的**单文件内嵌 `[Fonts]` `.ass`** 校验时**不传 `:fontsdir`**，直接验证 100% 从 `[Fonts]` 内存解码加载（Phase 0 尚未内嵌的预览示例才临时传 `:fontsdir`）。
> **关键提示**：对**未平移时间轴的全片生产 `.ass`** 使用输入前置 `-ss` 快速寻址时，**必须加 `-copyts`** 且后置 `-ss` 使用**绝对时间戳**；否则前置 `-ss` 会把帧 PTS 归零，导致 `ass` 滤镜把 `00:00:00` 的开场字幕烧到目标画面上！

```powershell
# 推荐快捷方式：一键自动采样最多 9 类活跃事件并严格无 fontsdir 渲染拼接 1 张视觉 QA 拼图 + 扫回退告警：
& $PY_ASR -B "$SCRIPTS\preview_theme_frames.py" --mode verify --mkv "$MKV" --ass "<FINAL_ASS>" --proj-dir "$PROJ" --out "$PROJ\preview\qa_verify.png"

# 手动抽单帧 PNG（-copyts 保留原片绝对 PTS：先 -ss 粗定位到事件前 ~4s，再滤镜后 -ss 精定位到目标绝对时间）
$MKV = "<MKV>"
$ASS = "D\:/视频/concert.ass"

ffmpeg -y -hide_banner -loglevel debug `
  -copyts -ss 00:22:08.800 -i "$MKV" `
  -vf "ass='${ASS}'" `
  -ss 00:22:13.000 -frames:v 1 "$PROJ\tmp\check_lyric.png" 2>&1 |
  Tee-Object -Variable fflog | Out-Null

# 校验全部子集字体均从 [Fonts] 内存解码，且 0 字体回退 / 0 缺字
$fflog | Select-String -Pattern "Fontname:|fontselect:|Glyph .* not found|fallback"
```

### 7.1 ASS `\an5` / 非 `\an7` 矢量绘图零原点自动审计（防 `libass`/mpv 装饰偏移）

> `libass`（NeoPlayer `mpv` / `mpv-android` / FFmpeg / PotPlayer）对 `\p1`/`\p4` 使用 `\an5\pos(cx,cy)` 时固定按 `[0, max_x] × [0, max_y]` 居中，任何 `min_x > 0` 或 `min_y > 0` 的矢量都会整体向右/向下甩偏。生产流程已由 `ass_core.audit_vector_zero_origin()` 与 `verify_ass_gates.py` 自动逐块解析 `{...}` 覆写标签（含多标签同块如 `{\an5\p4\1c&HFFFFFF&}` 与 `Style:` 默认 `Alignment`）强制断言 `NON_ZERO_ORIGIN_NON_AN7_COUNT == 0`；自写矢量插件请务必调用 `ass_core.normalize_p_zero(path)` 归零原点。独立检查示例：

```python
from pathlib import Path
import sys
sys.path.insert(0, r"<TOOL_ROOT>\scripts")
from ass_core import audit_vector_zero_origin

ass_text = Path(r"<FINAL_ASS>").read_text(encoding="utf-8-sig")
_, _, bad = audit_vector_zero_origin(ass_text)
assert len(bad) == 0, f"NON_ZERO_ORIGIN_NON_AN7_COUNT={len(bad)}: {bad[:5]}"
```

---

## 8. TrueType `cmap` 100% 字符覆盖校验（纯 Python 标准库零依赖）

专治 Windows 看似正常、复制到安卓手机出现 `□□□` 豆腐块的问题（已在 `yumindb.ttf` / `STZHONGS.TTF` / `pala.ttf` 实测验证：`pala.ttf` 缺失 `Ⅲ ▽ △ ❖ ↑ 「 」`，`STZHONGS.TTF` 缺失 `❖`，而 `yumindb.ttf` 全含）：

```python
import struct
from pathlib import Path

def read_ttf_cmap(ttf_path: Path) -> set[int]:
    """解析静态 .ttf 的 Unicode cmap (format 4 + format 12)，返回已覆盖码位集合。"""
    data = ttf_path.read_bytes()
    num_tables = struct.unpack(">H", data[4:6])[0]
    tables = {}
    for i in range(num_tables):
        off = 12 + i * 16
        tag, _, tbl_off, tbl_len = struct.unpack(">4sIII", data[off:off + 16])
        tables[tag] = (tbl_off, tbl_len)

    cmap_off, _ = tables[b"cmap"]
    num_sub = struct.unpack(">H", data[cmap_off + 2:cmap_off + 4])[0]
    cps: set[int] = set()
    for i in range(num_sub):
        rec = cmap_off + 4 + i * 8
        pid, _, sub_off = struct.unpack(">HHI", data[rec:rec + 8])
        if pid not in (0, 3):  # Unicode / Windows Unicode
            continue
        pos = cmap_off + sub_off
        fmt = struct.unpack(">H", data[pos:pos + 2])[0]
        if fmt == 4:
            seg_cnt = struct.unpack(">H", data[pos + 6:pos + 8])[0] // 2
            end_codes = struct.unpack(f">{seg_cnt}H", data[pos + 14:pos + 14 + 2 * seg_cnt])
            st_off = pos + 16 + 2 * seg_cnt
            start_codes = struct.unpack(f">{seg_cnt}H", data[st_off:st_off + 2 * seg_cnt])
            dl_off = st_off + 2 * seg_cnt
            id_deltas = struct.unpack(f">{seg_cnt}h", data[dl_off:dl_off + 2 * seg_cnt])
            ro_off = dl_off + 2 * seg_cnt
            id_ro = struct.unpack(f">{seg_cnt}H", data[ro_off:ro_off + 2 * seg_cnt])
            for si in range(seg_cnt):
                sc, ec, dl, ro = start_codes[si], end_codes[si], id_deltas[si], id_ro[si]
                if sc == 0xFFFF:
                    continue
                for cp in range(sc, ec + 1):
                    if ro == 0:
                        gid = (cp + dl) & 0xFFFF
                    else:
                        g_off = ro_off + 2 * si + ro + 2 * (cp - sc)
                        raw = struct.unpack(">H", data[g_off:g_off + 2])[0]
                        gid = (raw + dl) & 0xFFFF if raw else 0
                    if gid != 0:
                        cps.add(cp)
        elif fmt == 12:
            n_groups = struct.unpack(">I", data[pos + 12:pos + 16])[0]
            for g in range(n_groups):
                gpos = pos + 16 + g * 12
                sc, ec, sg = struct.unpack(">III", data[gpos:gpos + 12])
                for cp in range(sc, ec + 1):
                    if sg + (cp - sc) != 0:
                        cps.add(cp)
    return cps

# 使用方式：解析 ASS 每条 Dialogue 的有效字体（Style 默认字体 + 行内 \fn 覆盖），
# 逐字符断言 ord(ch) in font_cmaps[active_font]；若缺字则对该字符自动包裹
# {\fn<含该字的已打包字体>}ch{\fn<原字体>}，实现 100.0% 覆盖！
```

> 若字体为 `.ttc` 合集或需同步读取 OpenType `name` 表（检查 `nameID 1/2` 与 `nameID 16/17` 在 Android `fontconfig` 下的家族名映射），可用 `uv pip install fonttools` 后通过 `TTCollection` / `TTFont["name"]` 与 `TTFont.getBestCmap()` 检查。

---

## 9. 视频烧录压制参考命令（AMD Radeon 780M `h264_amf` 硬压 & `libx264` 软压）

> 注意：10-bit x264 蓝光源烧录字幕输出 8-bit 通用 MP4 时，`-vf` 末端必须串联 **`format=yuv420p`**。

### 9.1 AMD Radeon 780M 硬件压制（`h264_amf`，极速出片 / 移动端分享）

```powershell
# FFmpeg 9.0.1 验证参数：QVBR 质量优先模式，8-bit High Profile（直接读取单文件内嵌 [Fonts] .ass）
ffmpeg -y -hide_banner `
  -i "$MKV" `
  -vf "ass='${ASS}',format=yuv420p" `
  -c:v h264_amf -usage high_quality -quality quality -profile high `
  -rc qvbr -qvbr_quality_level 20 `
  -c:a aac -b:a 192k -ac 2 `
  -movflags +faststart "<VIDEO_DIR>\concert_hardsub_amf.mp4"
```

### 9.2 CPU `libx264` 高画质软压（仅当用户明确要求截片/高画质硬压时使用；常规字幕风格预览只用 §7 静态截图 PNG，不渲染示例视频）

```powershell
# 仅在需要输出局部硬压片段时使用（-copyts 对齐原片绝对时间戳，再用 setpts/asetpts 将输出 MP4 归零为 start_time=0.000）
ffmpeg -y -hide_banner `
  -copyts -ss 01:11:16.800 -t 19.000 -i "$MKV" `
  -vf "ass='${ASS}',setpts=PTS-STARTPTS,format=yuv420p" `
  -af "asetpts=PTS-STARTPTS" `
  -c:v libx264 -preset fast -crf 20 `
  -c:a aac -b:a 192k -ac 2 `
  -movflags +faststart "$PROJ\preview\clip_hardsub.mp4"
```

---

## 10. 字体子集化 + ASS `[Fonts]` 单文件内嵌（实测 `25.36 MB → 0.92 MB`）

### 10.1 永久 `venv` 已预装 `fontTools`（换新机时补装命令）

```powershell
$uv = "uv"
& $uv pip install --python "<TOOL_ROOT>\venv\Scripts\python.exe" fonttools
```

### 10.2 子集化、重命名 OpenType 家族名与 ASS 专用 6-bit `+33` UUencode

```python
from fontTools.subset import Options, Subsetter, load_font, save_font

def subset_and_rename(src_ttf: str, out_ttf: str, codepoints: set[int],
                      family: str, subfamily: str, full: str, ps: str):
    opts = Options()
    # 保留横排字距/连字度量，丢弃日文字体冗余竖排/历史 GSUB 巨表（12.6MB -> 381KB）
    opts.layout_features = ["kern", "liga", "ccmp", "locl", "mark", "mkmk", "calt"]
    opts.hinting = True
    opts.notdef_outline = True
    opts.legacy_kern = True
    opts.glyph_names = False

    font = load_font(src_ttf, opts)
    subsetter = Subsetter(options=opts)
    subsetter.populate(unicodes=codepoints | {0x20, 0xA0})
    subsetter.subset(font)

    # 清除全部语言旧家族名，写入唯一隔离族名（防测试时误命中系统字体）
    nt = font["name"]
    nt.names = [r for r in nt.names if r.nameID not in {1, 2, 3, 4, 6, 16, 17, 18, 21, 22}]
    for nid, val in [(1, family), (2, subfamily), (3, f"{ps}-Sub"),
                     (4, full), (6, ps), (16, family), (17, subfamily)]:
        nt.setName(val, nid, 3, 1, 0x0409)  # Windows Unicode BMP
        nt.setName(val, nid, 1, 0, 0)       # Mac Roman
    save_font(font, out_ttf, opts)
    font.close()

def ass_uu_encode(data: bytes) -> list[str]:
    """libass/Aegisub [Fonts] 专用编码：每 6-bit + 33，每行 80 字符，无行首长度字节。"""
    out = []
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
    return [s[j:j + 80] for j in range(0, len(s), 80)]
```

### 10.3 无 `fontsdir` 脱机验证（证明 `libass` 100% 从 `[Fonts]` 内存解码）

```powershell
# 不传 fontsdir，日志必须出现 Fontname: AM_*.ttf 与 fontselect -> AM_*，且 0 fallback
ffmpeg -hide_banner -loglevel debug -y -copyts -ss 00:52:56.500 -i "$MKV" `
  -vf "ass='D\:/视频/concert_embedded.ass'" -ss 00:52:58.500 -frames:v 1 -f null - 2>&1 |
  Select-String -Pattern "Fontname:|fontselect|fallback|Glyph"
```

---

## 11. 新增乐队扩展配方（Adding a New Band: Config-Only + Custom Vector Geometry Plugin）

`ass_core.resolve_theme_path()` 自动扫描 `library/themes/*.json` 中的 `"aliases"` 字段，`build_ass_unified.py` 内置插件注册表与声明式 `"custom_vector"` 渲染器，**新增任意乐队均无需改动核心引擎脚本**。

### 11.1 纯配置新增乐队（Config-Only + 声明式 `custom_vector`）

复制任一现有主题至 `<TOOL_ROOT>\library\themes\<new_band>.json`，配置静态字体、成员色板、`"aliases"`、`"min_anim_dur_ms"`、`"actor_fallback_chapter"`，并将 `"plugins"` 指向内置 `"custom_vector"` 搭配 `"vector_specs"`（所有非 `\an7` 路径自动经 `ass_core.normalize_p_zero()` 归一化，零规则 #10 违例风险）：

```json
{
  "band": "poppin_party",
  "display_name": "Poppin'Party",
  "aliases": ["popipa", "poppinparty", "poppin-party", "poppin_party"],
  "min_anim_dur_ms": 150,
  "actor_fallback_chapter": false,
  "plugins": {
    "title_card": "custom_vector",
    "divider": "custom_vector",
    "speaker_badge_mc": "custom_vector",
    "speaker_badge_lyric": "custom_vector"
  },
  "vector_specs": {
    "divider": {
      "p_scale": 4,
      "an": 5,
      "min_hw": 180,
      "max_hw": 340,
      "half_height_px": 10,
      "paths": [
        {
          "path": "m 0 {cy} l {cx} 0 l {w} {cy} l {cx} {h}",
          "layer": 1, "sort_order": 20,
          "color": "&H1A1020&", "alpha": "&H48&",
          "bord": 1.2, "bord_color": "&H1A1020&", "blur": 1.6, "bloom": true
        },
        {
          "path": "m 0 {cy} l {cx} 0 l {w} {cy} l {cx} {h}",
          "layer": 2, "sort_order": 21,
          "color": "&H5255FF&", "color_climax": "&HFFFFFF&", "color_relay": "{MEMBER_BAR}",
          "alpha": "&H10&", "bord": 0, "blur": 0.3, "bloom": true
        }
      ]
    },
    "speaker_badge": {
      "display_mode": "zh_en",
      "p_scale": 1,
      "an": 5,
      "paths": [
        {
          "path": "m 0 0 l {pw} 0 l {pw} 34 l 0 34",
          "side": "center", "layer": 0, "sort_order": 10,
          "color": "&H16101C&", "alpha": "&H22&",
          "bord": 1.2, "bord_color": "{MEMBER_BAR}", "blur": 0.4
        }
      ]
    },
    "title_card": {
      "bg_color": "&H16101C&",
      "accent_color": "&H5255FF&",
      "emblem_p_scale": 4,
      "emblem_path": "m 64 0 l 82 44 l 128 48 l 92 78 l 104 124 l 64 98 l 24 124 l 36 78 l 0 48 l 46 44"
    }
  }
}
```

配置完成后直接执行（`--band` 支持任意在 `"aliases"` 中声明的别名）：

```powershell
& $PY_ASR -B "$SCRIPTS\library_manager.py" doctor
& $PY_ASR -B "$SCRIPTS\build_ass_unified.py" --band popipa --proj-dir "$PROJ" --out-ass "$PROJ\output\concert_raw.ass"
& $PY_ASR -B "$SCRIPTS\embed_fonts_ass.py" --theme popipa --src-ass "$PROJ\output\concert_raw.ass" --out-ass "<FINAL_ASS>" --verify-ffmpeg --video "$MKV"
```

### 11.2 外置参数化 `\p4` 矢量插件（Drop-In Plugin）

当新乐队需要复杂专属舞台几何（多翼星芒、动态刻度、专属歌名卡动画）时，将插件文件放入 **`<TOOL_ROOT>\library\themes\plugins\<band>_fx.py`**（`build_ass_unified.py` 会自动扫描加载该目录下的 `*.py`，也可在主题 JSON 中用 `"plugins": {"custom_module": "<band>_fx.py", "divider": "star_burst", ...}` 显式指定）：

```python
# <TOOL_ROOT>\library\themes\plugins\poppin_party_fx.py
from typing import Any
from ass_core import AssEvent, FontRegistry, normalize_p_zero
from build_ass_unified import register_divider, register_speaker_badge, register_title_card


@register_divider("star_burst")
def _div_star_burst(
    out: list[AssEvent], s_cs: int, e_cs: int, jp_raw: str, zh_raw: str,
    y: int, mode: str, fi: int, fo: int, theme: dict[str, Any], freg: FontRegistry, accent_bgr: str = "",
) -> None:
    """Custom \p4 divider plugin — always normalize non-\an7 paths with normalize_p_zero()."""
    fad = f"\\fad({fi},{fo})"
    star = normalize_p_zero("m 40 0 l 52 28 l 80 30 l 58 48 l 66 78 l 40 62 l 14 78 l 22 48 l 0 30 l 28 28")
    col = accent_bgr or theme.get("palette", {}).get("accent_primary", "&H5255FF&")
    out.append(
        AssEvent(
            2, s_cs, e_cs, "FX_Draw", "div_star",
            f"{{\\an5\\pos(960,{y}){fad}\\1c{col}\\bord1.0\\3c&H140C18&\\blur0.4\\shad0\\p4}}{star}",
            21,
        )
    )


@register_speaker_badge("star_pill")
def _badge_star_pill(
    out: list[AssEvent], s_cs: int, e_cs: int, speaker_raw: str,
    y: int, fi: int, fo: int, actor: str, theme: dict[str, Any], freg: FontRegistry,
) -> tuple[str, str]:
    # Delegate or draw custom \p4 emblem + return (text_bgr, bar_bgr)
    ...


@register_title_card("star_card")
def _card_star_card(
    resolved: list[tuple[int, int, int, int, dict[str, Any]]],
    theme: dict[str, Any],
    freg: FontRegistry,
) -> tuple[list[AssEvent], list[dict[str, Any]]]:
    # Emit title card AssEvents aligned <0.01s to chapter start + return (events, summary)
    ...
```
