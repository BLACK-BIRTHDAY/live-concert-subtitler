# Live Concert Subtitler

**简体中文** | [English](README.en.md) | [日本語](README.ja.md)

> **面向日语 LIVE / 演唱会蓝光（BD / MKV）的声学精校双语特效 ASS 字幕工作流与自动化工具集**
> *An end-to-end, acoustically verified bilingual ASS subtitling workflow & CLI toolkit for Japanese live concerts (BD/MKV).*

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)

本仓库沉淀了一套在真实大型摇滚 / 声优 LIVE 蓝光（90–150 分钟、含强器乐伴奏 / 现场删改段 / 多人混响 MC / 朗读剧 / 安可）上反复踩坑与验证后的端到端工程工作流、25 个模块化 Python 工具脚本与 62 项自动化单元测试。既可**由个人制作者按步骤命令行使用**，也可作为 **AI Coding Agent 的 `SKILL.md` 技能目录**直接驱动。

> [!NOTE]
> **版权与隐私声明**：本开源仓库仅包含工作流规范、脚本代码、单元测试、5 套乐队视觉主题/词表配置模板与声优花名册框架；**不包含**任何受版权保护的完整歌词/LRC 文件、声纹特征向量（`.npz`）或大型模型权重。

---

## 为什么不直接整场丢进 Whisper？（核心工程理念）

1. **声学分治，拒绝一刀切**：现场密集吉他墙、鼓点、长前奏与欢呼会让整场直跑 ASR 大面积幻觉和漂移。本工作流将演唱会拆解为「纯器乐/Opening SE（零 ASR）」「歌曲（分离人声 + 已知歌词当て字音素强对齐 + Stage 1.5 孤岛补扫 + 20ms RMS 精修）」「常规 MC（`Haas-ja-v1.0` + 切片级局部 Whisper 混合回退 + 闭集声纹选择性抽帧）」「朗读/念白/谢幕（免 VAD 能量切片）」。
2. **已知歌词 + 当て字（義訓）音素强对齐**：官方歌词常出现汉字写法与唱音不一致（如 `天球 → そら`、`運命 → さだめ`）。通过 `sung_ja` 读音字段 + `SudachiPy` (`SplitMode.C`) 形态素消歧 + 半全局音素 DP + 20ms 人声 RMS 边界精修 + 吉他串音门控（`bleed_mask`），精准捕捉现场砍段、即兴长音与副歌删改。
3. **跨设备零豆腐块交付**：Windows DirectWrite 会静默借用系统回退字体掩盖缺字，到手机/平板（`mpv-android` / NeoPlayer）就变成 `□□□`。本工具链强制执行 **OpenCC 简繁与假名校验 + 100% 绑定字体 `cmap` 校验 + 字体子集化（体积压缩 ~95%）+ 单文件内嵌 `[Fonts]` + 无 `fontsdir` 脱机 FFmpeg 实帧渲染质检（Fail-Closed）**。
4. **纯本地与混合云端无缝切换**：支持无 NVIDIA 显卡的纯本地运行（AMD iGPU ROCm 人声分离 + CPU AVX-512 `faster-whisper` + Vulkan `speech.cpp`），也支持通过 `google-colab-cli` 将重算力全曲分离与 FP16 Whisper 异步托管到 Colab Pro（内置 `bootstrap ∥ 转码上传` 流式重叠、预热复用、多场同会话合批与 3 分钟熔断自动回退本机）。

---

## 全链路架构概览

```mermaid
flowchart LR
    P01["Phase 0.1: 全网搜现成字幕\n(结果出来前仅允许并行 Colab 热机)"] -->|"确认继续"| P02["Phase 0.2: 真实帧 10s 样式确认图 + 只读准备"]
    P01 -. "唯一允许并行 (--task warmup；复用现成字幕则停机)" .-> COLAB
    P02 --> S1["Stage 1: 章节拆轨与声学分析 + init_manifest"]
    S1 -->|"歌曲章节"| COLAB["默认 Colab song-pack (RoFormer + Whisper + Stage 1.5)\n或纯本地 ROCm 分离 + fast_lrc_check + CPU Whisper"]
    S1 -->|"MC / 朗读章节"| MC["Haas 双遍 + 切片级 Whisper 补漏\n+ ERes2NetV2 声纹 Contact Sheet + 软建议骨架"]
    COLAB --> ALIGN["Stage 2: 音素 DP + 20ms RMS 精修 + 吉他串音屏蔽"]
    MC --> ALIGNMC["MC 静音收紧 & 重叠消除"]
    ALIGN --> BUILD["Stage 3: build_ass_unified (可扩展主题/矢量插件)"]
    ALIGNMC --> BUILD
    BUILD --> EMBED["embed_fonts_ass (.ttc 拆包 + cmap + 子集化内嵌)"]
    EMBED --> VERIFY["Stage 4: verify_ass_gates (Fail-Closed §5.1-§5.4)\n+ preview_theme_frames 9 格真帧视觉 QA"]
    VERIFY --> ARCHIVE["Stage 5: archive 归档新曲 + enroll 声纹反哺"]
```

---

## 目录结构

```text
live-concert-subtitler/
├── SKILL.md                          # AI Agent 工作流主规范（含实测踩坑黑名单与质量门禁）
├── references/
│   ├── tool-commands.md              # 全套命令行速查、manifest Schema 与新乐队插件开发指南
│   └── ave-mujica-exitus-case-study.md # 早期单场实战复盘（历史基线，供参考特效思路）
├── scripts/                          # 25 个模块化 Python 脚本
│   ├── lcs_common.py                 # 共享路径/环境隔离/Manifest/原子IO/安全校验
│   ├── lib_phonetic.py               # Sudachi/罗马音音素转换与锚定幻觉过滤
│   ├── lib_rms.py                    # 16kHz 加载、20ms RMS 包络、吉他串音 bleed_mask
│   ├── lib_lrc.py                    # LRC 解析（多时间标签/BOM/[offset:]/双语去重）
│   ├── extract_and_analyze_chapters.py # MKV 章节智能拆轨（支持 RF64 >4GiB）+ 1s 声学侦察
│   ├── init_manifest.py              # 确定性合成并校验 audio/manifest.json
│   ├── separate_vocals_dml.py        # 本地 ROCm/DirectML 分层人声分离（MDX23C-HQ / RoFormer）
│   ├── fast_lrc_check.py             # ±1 FFT 20ms RMS + 3×15s 探针快筛（纯本地跳过 Whisper）
│   ├── run_asr_batch.py              # CPU INT8 faster-whisper 并发批处理
│   ├── recover_asr_gaps.py           # Stage 1.5：20ms 人声能量孤岛补扫
│   ├── transcribe_mc_local.py        # MC：Silero VAD v6.3 + Haas Vulkan0 双遍 + Whisper 混合回退
│   ├── voiceprint_manager.py         # 3D-Speaker ONNX 闭集声纹注册/盲分/交叉验证
│   ├── diarize_contact_sheet.py      # Nemotron 重叠检测 + 闭集声纹选择性 Contact Sheet 拼图
│   ├── draft_mc_bilingual.py         # 自动合并 MC 转写与声纹结果，生成上下文说话人软建议骨架
│   ├── align_lyrics.py               # 歌词音素半全局 DP + 20ms RMS 精修 + 现场改编捕捉
│   ├── align_mc.py                   # MC 词级波谷吸附与全局防重叠
│   ├── ass_core.py                   # ASS 底层核心、OpenCC 简繁门禁、Rule #10 零原点校验
│   ├── build_ass_unified.py          # 统一数据驱动 ASS 构建器（插件注册表 + 声明式 custom_vector）
│   ├── embed_fonts_ass.py            # .ttc 拆包 + cmap 100% 校验 + 字体子集化 + [Fonts] 内嵌
│   ├── verify_ass_gates.py           # Fail-Closed 终检门禁（§5.1-§5.4 + 无 fontsdir FFmpeg 验字）
│   ├── preview_theme_frames.py       # Phase 0.2 样式确认图 + §5.3 9 格真帧终检图一键生成
│   ├── run_pipeline.py               # 工程进度看板（status）与幂等阶段编排器
│   ├── colab_async_runner.py         # google-colab-cli 异步托管（预热/流式重叠/多场/自动回退）
│   ├── train_haas_lora_colab.py      # Colab Pro Haas-ja LoRA 微调与 GGUF 导出脚本（可选）
│   └── library_manager.py            # 曲库检索/导出/归档、LRCLIB 抓取、1:1 入库与 doctor 体检
├── library/
│   ├── themes/                       # 5 套纯静态字体+矢量主题配置（支持 aliases & custom_vector）
│   ├── glossaries/                   # 5 乐队 MC 专词、成员昵称与 ASR 同音陷阱词表
│   ├── voices/bands.json             # 乐队与声优阵容配置（支持多时期 lineup 过滤）
│   └── index.json                    # 曲库索引骨架
└── tests/                            # 62 项标准库 unittest 回归测试（零网络/零素材即可运行）
```

---

## 环境准备与快速开始

### 1. 基础环境要求
- **Python 3.12**（推荐 `uv` 管理虚拟环境）
- **FFmpeg / FFprobe**（需带 `libass` 支持，建议 FFmpeg 7+/9+）
- **静态字体**（严禁使用可变字体 VF，参见 `SKILL.md` 黑名单 #5；内置主题默认引用常见日/英/简中静态字体）

### 2. 安装依赖

```bash
git clone https://github.com/BLACK-BIRTHDAY/live-concert-subtitler.git
cd live-concert-subtitler

# 创建主环境（ASR、对齐、ASS 构建、子集化与质检）
python -m venv venv
# Windows: venv\Scripts\activate  |  Linux/macOS: source venv/bin/activate
pip install -r requirements_venv.txt
```

- **可选本地人声分离环境**（如本机无独显/使用 AMD ROCm 或 DirectML 分离）：可另建独立环境安装 `requirements_venv_rocm.txt` 中的 `audio-separator` 与对应硬件后端 PyTorch。
- **可选脱机/MC 推理模型**（存放于 `<TOOL_ROOT>/models/` 与 `<TOOL_ROOT>/bin/speech/`）：
  - 歌曲 ASR：`faster-whisper-large-v3-turbo`（由 `faster-whisper` / HuggingFace 下载至 `HF_HOME`）
  - MC 极速双遍 ASR & 说话人检测：[`nyosegawa/speech.cpp`](https://github.com/nyosegawa/speech.cpp) 预编译二进制 + [`Haas-ja-v1.0-GGUF`](https://huggingface.co/sakasegawa/Haas-ja-v1.0-GGUF) + [`Nemotron-3-Diarization`](https://huggingface.co/nvidia/Nemotron-3-Diarization) GGUF
  - MC 闭集声纹（ONNX）：3D-Speaker `ERes2NetV2` / `CAM++` ONNX 模型
  - MC VAD：`silero_vad_v6.3.onnx`

### 3. 一键体检与单元测试（无需下载任何模型即可跑通）

```bash
# 运行全部 62 项单元测试（零网络、零 MKV 依赖）
python -B -m unittest discover -s tests -v

# 检查环境包依赖、主题字体、词表规范与索引完整性
python -B scripts/library_manager.py doctor
```

### 4. 单场新演唱会标准用法

可通过环境变量 `LCS_TOOL_ROOT` 指定工具目录（默认自动定位仓库根目录）。详细命令与参数速查见 [references/tool-commands.md](references/tool-commands.md)：

```bash
# 0. Phase 0.2（仅在 Phase 0.1 现成字幕搜索出结果后执行）：10 秒从真实视频帧渲染 3 格样式确认图（不渲染示例视频）
python -B scripts/preview_theme_frames.py --mode style --mkv "/path/to/concert.mkv" --band mygo --out "/path/to/proj/preview/style_confirm.png"

# 1. 拆轨、声学分析并生成 manifest.json
python -B scripts/run_pipeline.py --proj-dir "/path/to/proj" --mkv "/path/to/concert.mkv" --band mygo --stage ingest

# 2. 查看全流程进度看板
python -B scripts/run_pipeline.py --proj-dir "/path/to/proj" --stage status

# 3. 跑音频（--mode colab 或 --mode local）、MC 与对齐
python -B scripts/run_pipeline.py --proj-dir "/path/to/proj" --band mygo --mode local --stage audio
python -B scripts/run_pipeline.py --proj-dir "/path/to/proj" --band mygo --mkv "/path/to/concert.mkv" --stage mc
# （校译 translations/ 后）
python -B scripts/run_pipeline.py --proj-dir "/path/to/proj" --band mygo --stage align

# 4. 统一构建 + 字体子集内嵌 + Fail-Closed 质检 + 9 格真帧终检图
python -B scripts/run_pipeline.py --proj-dir "/path/to/proj" --band mygo --stage build-verify
python -B scripts/preview_theme_frames.py --mode verify --mkv "/path/to/concert.mkv" --ass "/path/to/proj/output/concert.ass" --out "/path/to/proj/preview/qa_verify.png"
```

---

## 为新乐队定制样式与矢量特效（零核心代码改动）

无需修改 `ass_core.py` 或 `build_ass_unified.py`：
1. **纯配置扩展**：新增 `library/themes/<new_band>.json`，配置 `"aliases"`（自动动态发现）、字体列表、颜色样式，以及声明式 `"custom_vector"` `vector_specs`（自动经 `ass_core.normalize_p_zero` 归一至 `(0, 0)` 原点，满足 `libass` `\an5` 零偏移规范）。
2. **自定义参数化 `\p4` 矢量插件**：将独立模块放入 `library/themes/plugins/<band>_fx.py`，使用 `@register_divider` / `@register_speaker_badge` / `@register_title_card` 装饰器即可自动加载生效。详见 [references/tool-commands.md §11](references/tool-commands.md)。

---

## 十二条血泪踩坑黑名单（摘要）

完整条目与实测数据见 [SKILL.md §4](SKILL.md)：
- 严禁对唱歌开启 `vad_filter=True`（重型金属现场会丢 77%–99.7% 歌词）；
- 严禁将 `faster-whisper` 下的 `av` 升到 `>=16`，或对 `kotoba-whisper` 开 `word_timestamps=True`；
- 严禁裁剪章节 `t=0.0` 开头（仅允许用 `-t` 裁剪结尾掌声/Solo）；
- 严禁在 `libass` 下直接用 Windows 可变字体（VF）或 `.ttc` 合集直接内嵌；
- 严禁依赖 `MarginV` 自动排布多层柔光，必须使用 `\an2\pos(960, y)` 像素锁定；
- 非 `\an7\pos(0,0)` 的 `\p1`/`\p4` 矢量路径必须强制归一化原点 `min_x == 0 && min_y == 0`（Rule #10）；
- 严禁把带片假名长音 `ー` 的当て字读音副标题混入纯中文样式（必须独立路由 `Title_Reading` / `Title_Sub_JP`）。

---

## License

[MIT](LICENSE)
