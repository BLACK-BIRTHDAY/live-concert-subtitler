---
name: live-concert-subtitler
description: 面向日语及多语种 LIVE 演唱会蓝光（BD/MKV）的双语特效字幕制作完整工作流，同时覆盖「无 MC 纯歌曲」与「含 MC / 幕间剧混合」两类场次。默认采用「本地轻控制面 + Colab Pro 歌曲整包卸载（`colab_async_runner.py --task song-pack`，`L4 → A100` 链 + 3 分钟 `exit 42` 熔断/中途断连自动回退本地 780M ROCm ∥ CPU）」混合架构；用户明确指定「不用 Colab / 纯本地 / 离线」时零网络探针直走纯本地主力（AMD 780M ROCm 10.2 ∥ Zen4 CPU INT8 + Vulkan0 Haas/Nemotron + ERes2NetV2 闭集声纹）；一次跑 ≥2 场联产时主动提醒用户是否切换 `A100,L4`。涵盖开场优先全网检索现成字幕（搜索结果出来之前除可选 Colab 热机外严禁执行任何其他工序）、让用户选样式前先出真实帧静态截图对比示例（不渲染示例视频）、5 乐队统一模板引擎（`ass_core.py` + `build_ass_unified.py` + `embed_fonts_ass.py`）、声学侦察分治、MC 专有名词词表与闭集声纹选择性 Contact Sheet 验声优、已知官方歌词当て字音素强对齐（含同源 Stage 1.5 人声能量孤岛补扫与 20ms RMS 精修）、libass 静态字体与矢量特效排版、独立声学与真帧渲染质检闭环，以及必做字体子集化并统一交付单文件内嵌 `[Fonts]` `.ass`（不再产出外置字体版或 `.srt`）。Use when 制作演唱会/LIVE/音乐会 BD 或 MKV 的中日/双语特效 ASS 字幕、处理无 MC 或含 MC 摇滚/金属现场人声分离与对齐、调度 Colab Pro 歌曲整包或本地 ROCm/Vulkan/CPU 流水线、设计 libass 舞台特效字幕或内嵌子集字体时。
---

# LIVE 演唱会双语字幕制作工作流（Live Concert Subtitler）

基于实测验证的端到端演唱会字幕工程方法论，优先追求**时间轴声学精确度、现场改编忠实度、舞台视觉美感与跨设备零回退渲染**。所有工具命令与代码模板见 [tool-commands.md](references/tool-commands.md)，完整实战复盘与哥特交响金属特效配方见 [ave-mujica-exitus-case-study.md](references/ave-mujica-exitus-case-study.md)。

---

## 1. 适用场景与决策树（Phase 0：先搜现成字幕、再给示例选样式、最后侦察分治）

> **最高铁律：绝不把整场 90–150 分钟的 LIVE 无脑直接丢进 Whisper 听写。**
> 现场器乐墙、鼓点、长前奏与欢呼声会让纯 ASR 大面积幻觉、漏唱和漂移。必须先排查网上是否已有现成字幕、先用真实帧静态示例帮用户敲定视觉样式、再探清场次结构分治处理。

### 第零步：开场必做两件事（先搜现成字幕 + 先出示例再让用户选样式）

#### 0.1 先去网上搜现成字幕（杜绝重复造轮子 · 全局硬门槛）

> **Phase 0.1 强门禁（最高执行顺序约束）**：在**全网现成字幕搜索结果出来之前，除可选的 Colab 热机（`colab_async_runner.py --task warmup --gpu-chain L4,A100 --idle-timeout-sec 600`，仅在用户未禁用 Colab 时允许并行拉起）外，严禁执行任何其他工序**——包括但不限于 `preview_theme_frames.py --mode style` 抽帧预览、`ffprobe` 探查、`library_manager.py lookup/fetch-lrc`、拆轨（`extract_and_analyze_chapters.py`）、`init_manifest.py`、歌单/歌词抓取、人声分离与 ASR。

第一时间全网检索是否已有本场 LIVE（对应 BD / DAY1·DAY2 版本）的现成外挂字幕（`.ass`/`.srt`）或字幕组公开资源（GitHub 字幕仓用 `gh` 检索，B 站 / 字幕库 / Bangumi / NGA / 贴吧 / Reddit / Nyaa 等公开站点用 `agent-reach` / 平台 CLI 检索）：

- **命中可用现成字幕**：向用户汇报来源、语种（中日双语/纯日）、是否含 MC、特效水准及与当前 BD 版本的匹配度，让用户决定：
  1. **直接复用精修（推荐省算力）**：跳过人声分离与全量 ASR（**若 Phase 0.1 已并行启动 Colab 热机，必须立即按 `warm_session.json` 中的 `colab_home` 停掉热机会话 `colab stop -s <session>`，杜绝空烧 CU**），只做时间轴偏移校验/精修、简体中文化校译、按用户选定风格翻新特效与字体子集化；
  2. **仅作参考底本**：进入 Phase 0.2 并走完整自制对齐流程（后续 `--reuse-session` 直接复用 Phase 0.1 已热机的 Colab 会话），将其用于歌单/歌词与翻译交叉核对。
- **未找到或仅有残缺 / 机翻 / 不同场次（如 DAY1 vs DAY2）版本**：如实告知用户未找到可直接复用的整场字幕（同巡演他场次可复用部分歌单与歌词译本），**此时才放行进入 Phase 0.2 与后续自制流程**（Phase 0.1 预热好的 Colab 会话待拆轨完毕后直接 `--reuse-session` 秒接）。

#### 0.2 让用户选字幕样式之前，必须先给真实画面静态截图示例

> **前置条件**：仅在 **Phase 0.1 现成字幕搜索结果出来** 并确认继续制作（自制或复用翻新样式）后，才启动本步骤。

**严禁只靠文字描述就让用户盲选字体和特效！** 在请用户决定字幕样式之前，必须先完成以下动作并「看图选型」：

1. **先抽真帧 + 扫静态字体 + Phase 0.2 隐藏并行**：
   - 使用 **`preview_theme_frames.py --mode style`** 约 10 秒一键从当前演唱会 MKV 自动抽取 3 个代表性真实舞台帧（开场歌名卡 + 强光舞台常规歌词含分割线 + MC 含 `Speaker_Tag`），结合本机可用**静态字体**（严禁 VF 可变字体）直接合成并拼接为 1 张带字体标注的静态确认图（严禁出示例 MP4）。
   - **已定型 5 乐队等拍板期隐藏并行提速（严格在 Phase 0.1 搜索出结果之后）**：在向用户发出 Phase 0.2 静态风格确认图并等待拍板的同时，可**并行执行零开销只读准备**（`ffprobe` 导出 `probe.json`、`library_manager.py lookup` 查曲库命中）；确认自制且未禁用 Colab 时，Stage 1 拆轨完毕即可直接用 **`--task song-pack --session <id> --reuse-session`** 秒接 Phase 0.1 已预热好的 Colab GPU 与缓存模型（若 Phase 0.1 未提前热机，也可在 Stage 1 拆轨时补拉 `--task warmup --idle-timeout-sec 600`）。
2. **按「是否已有同乐队已定型预设」分流渲染静态 PNG 示例（严禁出示例 MP4）**：
   - **已定型乐队样式直通模式（推荐提速，Phase 0 从 ~19 分钟压至 ~4 分钟）**：若 `<TOOL_ROOT>\library\themes\` 已存在该乐队的主题配置（目前已覆盖 5 乐队：`ave_mujica`「绯月歌剧」、`raise_a_suilen`「声波叛逆」、`mygo`「雾蓝诗笺」、`roselia`「深蓝蔷薇歌剧」、`togenashi_togeari`「赤刺朋克摇滚」，由统一引擎 `build_ass_unified.py --band <band>` + `embed_fonts_ass.py --theme <band>` 驱动；**新增乐队零核心代码改动**，只需新建含 `"aliases"` / `"min_anim_dur_ms"` / `"actor_fallback_chapter"` 与声明式 `"custom_vector"` `vector_specs` 的主题 JSON，或按需在 `library/themes/plugins/*.py` 放入 `@register_divider` / `@register_speaker_badge` / `@register_title_card` 外置 `\p4` 矢量插件并调用 `ass_core.normalize_p_zero`）且用户未明确要求换新风格，直接运行 `preview_theme_frames.py --mode style --mkv "$MKV" --band <band> --out "$PROJ\preview\style_confirm.png"` 渲染 1 张 3 格确认图（歌名卡 + 歌词 + MC），用户看一眼确认或提出微调即全速启动，无需从零重画 3 套方案。
   - **新乐队 / 换风格对比模式**：主动渲染 2–3 套备选静态 PNG 对比图集烧录到上述真实帧上供用户对比（明确标注所用静态字体名与排版特性，严禁渲染动态 MP4）。
3. **看完示例后一步拍板即可启动**：
   - **样式拍板**：用户从示例图中确认样式（或提出微调）；
   - **默认固定项（无需反复追问）**：
     - **交付物**：统一只交付**单文件内嵌子集 `[Fonts]` `.ass`**（默认与源视频同目录同名、100% `cmap` 覆盖、无 `fontsdir` 脱机验证零缺字）；**不产出外置子集字体版（`_extfonts.ass` + `fonts/`）与纯净 `.srt`**；
     - **算力后端路由规则（自动分流，单场无需反问）**：
       - **未指定禁用 Colab 时（默认）**：拆轨 / 视觉排查 / MC（本地 `Haas` Vulkan0 + 切片级 Whisper 混合回退 + `ERes2NetV2` 选择性 Contact Sheet）/ 对齐 / ASS / 字体子集化 / Verifier 留在本地；**全部歌曲重算力默认托管 Colab Pro `colab_async_runner.py --task song-pack --gpu-chain L4,A100 --auto-fallback`**（内置 `bootstrap ∥ 本地 FLAC 预转上传` 流式 `.ready` 队列重叠，上传期间零 GPU 空转；支持 `--task warmup` + `--reuse-session` 复用预热会话；远端全曲 `MelBand-RoFormer Kim FT2-bleedless ov=2` + CUDA FP16 `large-v3-turbo` + Stage 1.5 → 逐首原子回传 `align/asr/chXX_asr.json` + 16k FLAC 本地解包 `vocals_16k/chXX_vocals.wav`；180s `L4→A100` 熔断或中途断连自动无缝切回本地 780M ROCm ∥ CPU 续跑剩余曲目）。
       - **一次跑 ≥2 场联产时（如 DAY1 + DAY2）**：若用户未禁用 Colab，**开跑前必须主动提醒并询问用户是否切 `--gpu-chain A100,L4`**，并直接通过 **`--proj-dirs <day1> <day2>`** 在单个 Colab 会话内共享依赖与模型批跑多场（唯一远端键 `p0_chXX`/`p1_chXX` 自动按场原子落盘与按场回退，连跑 35–50 首歌可省 ~8–10 分钟；未指定则维持默认 `L4,A100`）。
       - **用户明确指定「不用 Colab / 纯本地 / 离线跑」时**：**零网络探针、不调用 `colab.exe`**，直接走纯本地主力（AMD 780M 原生 ROCm 10.2 `MDX23C-HQ` + `fast_lrc_check.py` ∥ Zen4 CPU INT8 `run_asr_batch.py` → 本地 `recover_asr_gaps.py`）。

### 第一步：三合一快速侦察

1. **MKV 元数据探查**：用 `ffprobe` 导出 JSON，锁定视频分辨率/色彩矩阵（如 `1080p x264 10bit TV.709`）、精确总时长、无损音轨规格（如 `48kHz 24-bit FLAC`）与全章节起止时间戳。
2. **场次结构与歌单核验**：交叉核对官方新闻稿/碟报/演出报道，明确曲目顺序、作词/作曲/编曲信息，以及是否包含 MC、安可、幕间剧（朗読/寸劇）或器乐独奏。
3. **声学分段 + 关键帧视觉摸底 + `manifest.json` 合成**：
   - 调用 `extract_and_analyze_chapters.py` 按音频编码智能拆轨并导出 `audio/probe.json` 与 `audio/chapter_audio_structure.json`：未压缩 `pcm_*` 音轨直接按章节并行从 MKV 精确切片（零 1.8 GB 临时全轨 WAV 读写，`--priority-first 4` 供纯本地模式让 780M 立即开工）；压缩无损轨（FLAC/TrueHD）单遍解码临时 24-bit RF64 WAV 后并行切片并即删。随后调用 **`init_manifest.py`** 合并 `probe.json`、`chapter_audio_structure.json` 与 `research/setlist.json`，确定性生成并校验规范的 `audio/manifest.json`。
   - 对每章计算 1 秒级 RMS、低频（`<300Hz`）与人声频带（`300–3400Hz`）能量比，结合章节时长与录音室版时长差值自动标记异常章节；**默认 Colab `song-pack` 模式跳过本地 `fast_lrc_check.py` 全曲直跑 L4 Whisper + Stage 1.5**（仅耗 ~1.5 分钟且零误跳现场改编）；仅在**纯本地模式**下对带 `.lrc` 的曲目运行 `fast_lrc_check.py`（**契约 4A：`vocals_16k/chXX_vocals.wav` 始终必选**，780M ROCm `fast` 仅 ~27s/首；`fast_lrc_check.py` 跳过的是全首 CPU Whisper ASR 与 Stage 1.5，而非人声分离！借 `±1` FFT 20ms RMS 全局互相关 + 前/中/后 3×15s Whisper 验真 + Gate 4 起止 RMS 门禁（叠加原音吉他 `bleed_mask` 防摇滚器乐 Solo 误拒），并由 `align_lyrics.py` 直读 `fast_lrc_report.json` 做 LRC 平移 + 20ms RMS 精修）。
   - 用 `ffmpeg` 抽检各章开头 `+3s/+10s/+20s/+35s` 及尾声关键帧做**人工视觉排查**，确认 BD 是否已有内嵌歌名卡、滚动 Staff 或底部屏显字幕；若存在底部文字遮挡（如幕间朗读屏显诗句），可在 `<proj>/ocr/*.json` 写入对应时间区间，由 `build_ass_unified.py` 的可选底部碰撞钩子自动将其路由至顶部轨道（`Narr_Top_*` / `ChorusBG_Top_*`）。

### 第二步：内容分治决策树

| 识别到的场次/段落形态 | 典型代表 | 处理策略 |
|---|---|---|
| **A. 纯歌曲无 MC** | Ave Mujica「Exitus」（0 MC、17 曲连唱 + 2 器乐 Solo + 谢幕） | 按章节 1:1 拆治：纯器乐/Opening SE/Solo/谢幕仅出标题卡、**绝不送 ASR**；歌曲章节全部走「人声分离 + 已知歌词强对齐」。 |
| **B. 歌曲 + MC 混合** | 常规摇滚/声优/偶像 LIVE | 先按章节 + 能量/频谱边界把歌曲与 MC 隔离：歌曲段走「人声分离 + 已知歌词强对齐（`vad_filter=False`）」；MC 谈话段用**原始音轨**跑 ASR 听写（可酌情启用保守 VAD）+ 语义断句精翻，与歌词使用独立 ASS 样式轨道。 |
| **C. 含幕间剧 / 朗读剧** | 概念剧情向 LIVE | 归为独立台本段：有官方台本/脚本则走台本强对齐；无台本则按原始干净音轨精听校译，标注说话人并独立设样式。 |
| **D. 曲内插入耳语/念白/非语义音效** | 曲中气声耳语、说唱念白、弹舌/叹息 | 留在歌曲内部处理，在歌词 JSON 中用 `type`/`style` 区分（`whisper`/`spoken`/`chorus_bg`/`sfx_events`）；极轻耳语需用**原始音轨 ASR 交叉复核**以防人声分离衰减。 |

---

## 2. 混合算力架构（默认 Colab Pro `song-pack` + 纯本地零探针回退）与 C 盘红线策略

> **默认 Colab Pro 歌曲整包卸载 + 纯本地兜底策略（2026-11-29 升级）**：
> - **默认主力（用户未指定禁用 Colab）**：拆轨、视觉排查、MC（`Haas` Vulkan0 + 切片级 Whisper 混合回退 + `ERes2NetV2` 选择性 Contact Sheet）、`align_lyrics.py`、ASS 构建、字体子集化与 Verifier 全部留在本地；**全部歌曲重算力一键交给 `colab_async_runner.py --task song-pack --gpu-chain L4,A100 --auto-fallback`**（通过官方 `google-colab-cli` v0.8.0：`nohup` + JSON 状态短轮询 + 15 MB SHA-256 分片传输 + D 盘状态隔离）。内置 **`bootstrap ∥ 本地 44.1kHz 16-bit FLAC 预转上传` 流式 `.ready` 队列重叠**（t=0 立刻在远端并发装依赖与预拉模型，边编码边上传、上传即入队处理，彻底消除上传期 GPU 空烧），并支持在 **Phase 0.1 搜现成字幕时即作为唯一允许并行的后台工序**拉起 **`--task warmup --idle-timeout-sec 600`** 提前预热 VM（其余所有工序严格等待搜索结果；若命中现成字幕转精修无需分离/ASR 则立即停机，走自制则在拆轨完成后以 **`--session <id> --reuse-session`** 秒接）；远端全曲拉满 `MelBand-RoFormer Kim FT2-bleedless (ov=2)` + CUDA FP16 `faster-whisper large-v3-turbo (beam_size=5)` + 同源 Stage 1.5 `recover_asr_gaps.py`，逐首原子回传 `align/asr/chXX_asr.json`（及可选 `--raw-chapters` 的 `chXX_raw_asr.json`）与 ~2.2 MB 16k 单声道 FLAC（本地解包为 `audio/vocals_16k/chXX_vocals.wav`）。单场 ~10–12 分钟仅耗 **~0.35–0.45 CU**，且全曲享受零吉他串音外科手术分离。
> - **多场联产（≥2 场）提醒与批跑规则**：当用户一次下达 ≥2 场任务且未禁用 Colab 时，开跑前主动询问是否切 `--gpu-chain A100,L4`，直接用 **`--proj-dirs <day1> <day2>`** 在单会话内共享依赖与缓存模型批跑全部场次（远端自动隔离 `p0_chXX`/`p1_chXX` 并按场原子落盘与回退，连跑 35–50 首歌可额外省 ~8–10 分钟）。
> - **3 分钟硬熔断 & 中途断连自动回退**：`--timeout-provision-sec 180` 内按 `L4 (90s) → A100 (90s)` 顺延分配（遇 `401/403` 认证错误立即秒断不空等），超时退 `exit 42` 或中途连续轮询失联时，`--auto-fallback` 保留已落盘曲目并自动切回**本地全套歌曲流水线**（780M ROCm `MDX23C-HQ` fast ∥ Zen4 CPU 2×4T `run_asr_batch.py` → 参数化 `recover_asr_gaps.py`）。
> - **纯本地模式（用户明确要求不用 Colab / 纯本地 / 离线）**：零网络探针、不调用 `colab.exe`，全流程直接在本机（`Ryzen 7 8745HS` AVX-512 + `Radeon 780M` ROCm 10.2 / Vulkan0）~14–20 分钟闭环完成。

### 2.1 永久共享工具库（`<TOOL_ROOT>\`）

在无 NVIDIA 独显、仅配备 AMD 核显（`Ryzen 7 8745HS` 8C/16T Zen4 AVX-512 + `Radeon 780M` iGPU）且 **C 盘紧缺（~8–11 GB）** 的 Windows 机器上，所有可复用环境、脱机模型与脚本模板已永久安装在 **`<TOOL_ROOT>\`**（新演唱会只需在 `D:\<project>\` 放本次素材，**零重复安装、零 C 盘写入**）：

- **永久共享路径**（`$TOOL_ROOT = "<TOOL_ROOT>"`）：
  - `python\` — 独立 Python 3.12.13 运行时（完全脱离 C 盘）
  - `venv\` — ASR（`faster-whisper 1.2.1` + `ctranslate2 4.9.1`）、日语词典对齐（`SudachiPy 0.7.0 + SudachiDict-core 20261015` + `pykakasi` 转罗马音兜底）、`Pillow` 与 `fontTools` 字体子集化环境
  - `venv_rocm\` — **统一 AMD 原生 Windows ROCm 10.2 PyTorch（`torch==2.15.0+rocm10.2.0`, `gfx1103` 12.5 GB 统一显存）分层人声分离环境**，供纯本地模式与 Colab 熔断回退使用，同时承载常规高速档（`MDX23C-8KFFT-InstVoc_HQ` `ov=1`, `7.2–8.35x RT`）与难曲外科手术档（`MelBand-RoFormer Kim FT2-bleedless` `ov=2`, `1.91x RT`），已彻底淘汰 2023 `Kim_Vocal_2.onnx` 与老旧 `torch-directml` 环境
  - `models\audio_separator\` — 本地 `MDX23C-8KFFT-InstVoc_HQ.ckpt`（本地/回退常规主力）与 `mel_band_roformer_kim_ft2_bleedless_unwa.ckpt`（本地难曲外科手术）
  - `bin\speech\` — 独立零依赖 **`speech.cpp v0.11.2`**（Windows x64 Vulkan/CPU，零 CUDA，零 `%LOCALAPPDATA%` 写入）
  - `models\gguf\` — `Haas-616M-ja-v1.0-Q8_0.gguf`（656 MB，常规 MC 主力双遍 ASR）与 `Nemotron-3-Diarization-99M-Q8_0.gguf`（106 MB，MC 200x RT 换人/重叠段检测；1B 候选 LoRA 已实测归档结论并清除）
  - `models\voices\` — 3D-Speaker 轻量 ONNX 闭集声纹模型：`3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx`（主力，`ERes2NetV2`）与 `3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx`（备选，`CAM++`）
  - `models\vad\` — 官方 **`silero_vad_v6.3.onnx`**（2026-11-20，由 `transcribe_mc_local.py` 原生挂入 `Haas` 切段与 `Whisper` 回退）
  - `models\hf\` — `faster-whisper-large-v3-turbo` 脱机缓存（`HF_HOME` 指向此处即可 `local_files_only=True` 秒载，歌曲对齐永久主力）
  - `cache\uv\` 与 `cache\miopen\` — `uv` 本地 wheel 缓存与 ROCm MIOpen 永久内核编译缓存（仅 376 KB，避免跨进程重复编译与写 C 盘）
  - `library\` — **5 乐队永久曲库、主题、词表与声纹库**：
    - `songs/<band>/<slug>.json` & `lrc/<band>/<slug>.lrc` & `index.json`（已归档 **26 首 RAS + 17 首 Ave Mujica + 20 首 MyGO!!!!! = 63 首精校曲 / 58 份 `.lrc`**，通过 `library_manager.py lookup / export / archive` 秒级复用）
    - `themes/<band>.json` & `themes/plugins/*.py` — 5 乐队统一视觉主题配置（`ave_mujica`、`raise_a_suilen`、`mygo`、`roselia`、`togenashi_togeari`，全部校验 0 VF 可变字体、内置 `"aliases"` 动态别名发现、`"min_anim_dur_ms"`、`"actor_fallback_chapter"` 与 `narration*`/`relay` 完整样式）及可选外置参数化 `\p4` 矢量插件目录
    - `glossaries/<band>.json` — 5 乐队 MC 专词/陷阱词表（含 `roselia.json` 2 时期 7 VA `current`/`gen1`/`transition_2018` 与 `togenashi_togeari.json` `5member`/`3member` 阵容）
    - `voices\bands.json` & `voices\va\<va_id>.npz` — VA 级闭集声纹库（已入库 MyGO!!!!! 5 VA + RAISE A SUILEN 5 VA 共 **10 份 `.npz`**，并内置 5 乐队花名册与阵容过滤）
  - `scripts\` & `tests\` — 共 **25 份**共享底层模块与通用流水线脚本（+ 全套回归测试）：
    - 共享底座（4 份）：`lcs_common.py`（路径/D 盘强覆写环境/Manifest 契约/原子读写/双日回退）、`lib_phonetic.py`（Sudachi+kakasi 音素流与锚定幻觉过滤）、`lib_rms.py`（20ms RMS 包络、吉他串音 `bleed_mask` 与谷底切段）、`lib_lrc.py`（LRC 解析与双日/曲库解析）；
    - 流水线与胶水脚本（21 份）：`run_pipeline.py`（`--stage status` 进度看板 + `ingest`/`audio`/`mc`/`align`/`build-verify`/`archive` 幂等阶段编排，Stage 5 `archive` 自动串联冷启动声纹 `enroll --append`）、`preview_theme_frames.py`（Phase 0.2 `--mode style` 10 秒 3 格风格确认图 & §5.3 `--mode verify` 无 `fontsdir` 终版最多 9 格视觉 QA 拼图）、`library_manager.py`（含 `lookup`/`export`/`archive`/`rebuild-index`/`doctor` 与新曲速通 `fetch-lrc`/`prepare-song`）、`extract_and_analyze_chapters.py`、`init_manifest.py`（确定性合成与校验 `audio/manifest.json`）、`fast_lrc_check.py`（纯本地定拍快筛，必选 `vocals_16k` + Gate 4 `bleed_mask`）、`colab_async_runner.py`（默认 `--task song-pack` `L4→A100` 链 + `bootstrap ∥ encode/upload` 流式 `.ready` 重叠 + `--task warmup`/`--reuse-session` + `--proj-dirs` 多场单会话批跑 + `--task separate`/`script` + 3 分钟熔断/中途断连本地全套自动回退）、`separate_vocals_dml.py`（本地 ROCm `--tier fast|surgical`，同时支持 `noisy: true` MC）、`train_haas_lora_colab.py`、`run_asr_batch.py`（默认输出 `<proj>/align/asr`）、`recover_asr_gaps.py`（参数化 Stage 1.5，Colab 与本地共享同源逻辑）、`transcribe_mc_local.py`（`Haas` Vulkan0 双遍 + 切片级强欢呼本地 Whisper 混合回退 `[HYBRID_WHISPER]`）、`voiceprint_manager.py`、`diarize_contact_sheet.py`（Nemotron + 声纹选择性 Contact Sheet）、`draft_mc_bilingual.py`（确定性合并 `mc_asr/*_whisper_mc.json` + `*_speakers.json` 生成 `translations/mc_bilingual.json` 骨架、保护已有 `zh` 译文，并为未锁定句生成上下文说话人软建议）、`align_lyrics.py`、`align_mc.py`、`ass_core.py`、`build_ass_unified.py`（含插件注册表与声明式 `custom_vector`）、`embed_fonts_ass.py`（必传 `--theme`，拒绝二次内嵌）、`verify_ass_gates.py`（全套 §5.1–§5.4 默认 Fail-Closed 门禁）；
    - 回归测试：`tests\`（`python -B -m unittest discover -s tests` 覆盖共享模块、胶水脚本、对齐边界、ASS/OpenCC/规则 #10 硬门禁与全部 8 项工作流优化）。

所有命令行会话与 Python 脚本顶部（**必须在 `import faster_whisper / torch / audio_separator` 之前**）强制指向 D 盘：

- `TEMP`, `TMP`, `TMPDIR` → `D:\<proj>\tmp`
- `UV_CACHE_DIR` → `<TOOL_ROOT>\cache\uv`
- `UV_PYTHON_INSTALL_DIR` → `<TOOL_ROOT>\python`
- `HF_HOME` → `<TOOL_ROOT>\models\hf`
- `MIOPEN_USER_DB_PATH` / `MIOPEN_CUSTOM_CACHE_DIR` → `<TOOL_ROOT>\cache\miopen`
- `PIP_CACHE_DIR` / `TORCH_HOME` / `XDG_CACHE_HOME` / `NUMBA_CACHE_DIR` / `POOCH_BASE_DIR` → `D:\<proj>\cache\...`
- `HF_HUB_DISABLE_SYMLINKS_WARNING=1`

> 实测效果：处理 86.5 分钟 17 首无损 FLAC 全流程结束后，C 盘缓存零增长（`~/.cache` 维持 7.6 MB）。

### 2.2 本地双隔离 Python 3.12 环境与分层 GPU/CPU 调度

1. **`<TOOL_ROOT>\venv`（ASR、对齐、拼版与字体子集化）**：`faster-whisper 1.2.1` + `ctranslate2 4.9.1`（AVX-512 INT8）+ 官方 `silero_vad_v6.3.onnx`（2026-11-20）+ **`av==15.1.0`（锁 `<16`）** + `sudachipy 0.7.0` + `sudachidict-core 20261015` + `pykakasi 2.3.0` + `jaconv 0.5.0` + `opencc-python-reimplemented 0.1.7` + `soundfile 0.14.0` + `numpy 2.5.5` + `fonttools 4.68.0` + `pillow 13.0.0`。
2. **`<TOOL_ROOT>\venv_rocm`（统一原生 Windows ROCm 10.2 分层人声分离）**：`torch==2.15.0+rocm10.2.0` (`gfx1103`, 12.5 GB 统一显存) + `audio-separator 0.48.0` + `onnxruntime-directml 1.24.4`。
   - **常规高速档（`--tier fast`，90% 曲目默认）**：`MDX23C-8KFFT-InstVoc_HQ.ckpt`（`overlap=1, batch_size=4, fp16 autocast`），热缓存实测 **`7.21–8.35x RT`**（单首 ~26–29s，下游 Whisper `mean_p=0.8762`、SIR `23.01 dB`），**速度与洁净度双杀 2023 `Kim_Vocal_2.onnx`**（`7.53x RT` / `mean_p=0.8440`）；
   - **难曲外科手术档（`--tier surgical`，按需点名 1–2 首极重金属/耳语曲）**：`mel_band_roformer_kim_ft2_bleedless_unwa.ckpt`（`overlap=2`，实测 `1.91x RT`、`mean_p=0.8870`、零吉他串音；若传 `--overlap 1` 可提至 `4.04x RT`）。
3. **APU 功耗与硬件调度策略（DeskOne T1 75–85W + 高性能电源实测）**：
   - **人声分离（780M iGPU / `venv_rocm`）**：原子 `os.replace()` 落盘 `chXX_vocals.wav`，通过 `MIOPEN_USER_DB_PATH` 永久复用编译缓存避免二次 JIT。
   - **歌曲 ASR 主力（Zen4 CPU AVX-512 INT8 / `venv`）**：实测 **780M ROCm FP16 Whisper (`2.6–5.4x RT`) 明显慢于 Zen4 AVX-512 INT8 (`6.0–8.0x RT`)**，且 **`Haas-ja-v1.0` 在 Ave Mujica 金属/英文混唱与 MyGO 摇滚歌上存在英文漏唱与 `+330..+570ms` TDT 拖音滞后**，因此**全部歌曲 ASR 永久锁定 CPU `faster-whisper`**（与 780M 分离双硬件并行不占关键路径）；
   - **MC ASR 主力（780M Vulkan0 `Haas-ja-v1.0` Q8_0 双遍 + 切片级本地 Whisper 混合回退 / `speech.cpp v0.11.2`）**：MC 无需 780M 分离，`transcribe_mc_local.py` 默认（`--engine auto --hybrid-whisper-fallback`）复用 **`Silero VAD v6.3`** + 300–3400Hz 掌声过滤间隙 + **`≤10s` 谷底切段**跑双遍（Pass 1 `--timestamps` 拿词时间轴 + Pass 2 `--keywords` 注入 `mc_glossary.json` 专词读音，规避 `speech.cpp` 两者互斥），常规 6.3 分钟 5 人 MC 实测 **`~30x RT`（双遍 ~11s）、字错率 `10.91%`**（较 Whisper `15.74%` 降 `4.83pp`，`MyGO!!!!!`/声优名/当て字曲名命中率碾压）；遇到强欢呼导致的单切片吞词/稀疏输出（`dur >= 3.0s` 且 300–3400Hz 人声活跃但 `cps < 0.6`）时，自动按需懒加载 CPU INT8 `faster-whisper` 仅补跑该异常切片并在 `mc_review_list.txt` 标 **`[HYBRID_WHISPER]`**（无异常切片时零加载开销）；整段持续强欢呼仍可随时 `--engine whisper` 全章回退。75–85W 高性能档可将 780M 分离 ∥ CPU Whisper 并发降速压至仅 ~19%。

---

## 3. 歌曲对齐核心工法（已知歌词强对齐 + 现场改编捕捉）

### 3.1 歌词与翻译前置标准化

1. **永久曲库优先命中 + 三源交叉核验**：
   - 先用 `library_manager.py lookup --band <band>` 检索 `<TOOL_ROOT>\library\`，命中曲目直接 `export` 导出纯净录音室版双语 JSON、`align_ja` 与 `.lrc`（零单场 `live_omitted` 污染），只对未入库新曲抓词校译；**每场终版验收通过后执行 `library_manager.py archive` 将新曲与词表反哺归档进曲库**。
   - 未入库新曲三源核验与速通助手：官方 CD Booklet / 官网精确演唱顺序日文歌词（展开所有重复副歌，**零假名括注残留、零简写**）；官译底本精校为**规范简体中文**（消除繁体与错别字、单行 ≤32 汉字）；直接调用 **`library_manager.py fetch-lrc`** 批量按歌单时长容差从 LRCLIB 抓取带时间戳 `.lrc` 至 `research/lrc/`，并用 **`library_manager.py prepare-song`** 一键校验严格 1:1 日中行数、执行 OpenCC `t2s` + 假名门禁（`--strict`）并原子生成 `idx: 0..N-1` 的 `translations/[songs/]chXX_bilingual.json` 与 `align_ja/chXX.txt`（自动跳过 `sfx` 行）。
2. **严格的 `1:1` 数据契约**：`chXX_bilingual.json` 中每条歌词携带连续 `idx: 0..N-1`，与 `align_ja/chXX.txt` 逐行严格 1:1 对应。
3. **为当て字 / 義訓添加 `sung_ja` 读音字段**（关键提分点！）：
   - 字幕展示用 `ja` 保留官方写法，对齐器优先读取 `sung_ja` 转换音素，彻底解决词面汉字与实际唱音不一致的问题：
     - `天球 → そら`、`輪舞曲 → ロンド`、`芸術 → アート`、`人生 → life`、`運命 → さだめ`、`Vision へ → 未来へ`、`私の世界 → わたしのほし`、`‘S’カレート → エスカレート`。
4. **结构化区分特殊唱段与非语义音效**：
   - `type`/`style` 标注 `whisper`（耳语）、`spoken` + `speaker`（念白/说唱）、`chorus_bg`（和声伴唱，与主唱重叠时自动上移至屏幕顶部轨道）、`vocable`（纯拟声/外语呼号，`zh: ""` 不生成空中文行）。
   - 非语义声响（如弹舌 `↑ / （啧）`）放入顶层 `sfx_events`（含 `after_idx`, `before_idx`, `skip_align: true`），**绝不占正文行号**以免干扰整曲单调对齐。

### 3.2 Stage 1：隔离人声词级 ASR

- **实测最优基线**：`language="ja"`, **`beam_size=5`**, `vad_filter=False`, `word_timestamps=True`, `condition_on_previous_text=False`。
  - **重要实测反直觉结论**：唱歌场景**不要为了提速把 `beam_size` 降到 `1`**！在重型金属 `M13 顔`（236.8s）上实测 `beam_size=1` 反而更慢（`108.4s`, `2.18x RT`），因为贪心解码更容易触发温度回退重试；保持 `beam_size=5` 搭配 **2 进程并发（各 `cpu_threads=4`）**才是稳妥提速方案。
- 对含极轻耳语、弱气声或纯清唱的曲目，补跑一份原始 `chXX.wav` ASR（仅补充与分离人声不重叠的时段并允许低 RMS），防止人声分离把气声吃掉。

### 3.3 Stage 1.5：人声能量孤岛补扫（Gap Recovery）

- **问题成因**：Whisper 按 30 秒滑窗解码；当窗内包含 >10s 器乐前奏或间奏静默时，模型易输出固定幻觉（如 `ご視聴ありがとうございました`/`初音ミク`/循环废词）并**直接跳过该窗口后半段的真实歌声**。
- **算法步骤**：
  1. 对 `chXX_vocals.wav` 计算 20ms hop / 40ms window 均方根能量包络（`rms_db`），按非静音帧 95 分位数自适应设定活跃阈值：`active_thresh = max(p95_db - 15.0, -36.0)`。
  2. 过滤掉已知幻觉词、重复废词及低对数概率长废段（`avg_logprob < -1.5` 且 `dur > 8s`），将有效 ASR 词覆盖范围（±0.35s）标为 `covered`。
  3. 找出 `(rms_db >= active_thresh) & (~covered)` 帧，桥接 ≤1.2s 短换气，保留活跃累计 ≥1.4s 且跨度 ≥1.8s 的孤岛；若孤岛 >26s，在其 35%–65% 区间最安静 RMS 谷底递归切分（防止再次撞 30s 窗口）。
  4. **仅切片孤岛音频（前后 pad 0.4s，无前导长静音）重跑 `faster-whisper`**，将词时间戳加回 `pad_start` 并按原孤岛范围裁剪后合并进 `chXX_asr.json`。
- **实测效果**：在 Ave Mujica 17 首歌曲中一举补回 **47 段** 被首轮吞掉的开唱与间奏后入句（如 `ch02` `243.3–247.0s`、`ch03` 开场 `17.6–29.8s`、`ch13` 开场 `21.1–30.0s`）。

### 3.4 Stage 2：假名/罗马音单调 DP + 20ms RMS 精修

1. **整段 `SudachiPy 0.7.0 + SudachiDict-core 20261015` 形态素读音转音素（`pykakasi` 转罗马音兜底）**：对歌词行与整条 ASR segment 统一走 Sudachi `SplitMode.C` 词性消歧读音（跳过 `空白`/`補助記号`/`キゴウ`、助词 `は/へ/を` 转 `ワ/エ/オ`、保留英文原词；20 首 MyGO 实测精确命中率 `72.2%`，较 2011 年 `unidic-lite`/`cutlet` 6:1 胜出、较纯 `pykakasi` 提升 `+42.2pp`，现代外来语与常规汉字如 `ビニール越し`/`シンクロ`/`君` 全面精准），按原字符长度线性回映射到各词时间戳，再用 `simplify_romaji` 统一归一化到 `[a-z]` 紧凑音素流（合并长音、同化 `shi/si`、`ji/zi`、`l/r`、`v/b`、`f/h` 等日英常见音变）。
2. **向量化半全局 DP + 全局单调行级 DP**：
   - 使用 26×26 音素替换矩阵（完全匹配 `+2.0`，清浊/近音 `+0.75`，元音互换 `+0.25`，错配 `-1.3`，空位 `-1.0`）为每行歌词检索 top 候选，拒绝跨 >5.0s ASR 断层或 >3.2s 内部静默的跨段误连。
   - 全局单调 DP 按行序串接最优路径；对首轮未匹配的空隙，在左右已锚定区间 `[prev.j, next.i]` 内执行**非贪婪局部 DP（`bracketed_local_recovery`）**，并按字数下限预留未匹配行的最小时长，杜绝抢占相邻行。
3. **LRC 局部约束（严禁跨静默外推）**：
   - 录音室 `.lrc` 仅用于连续区段内的相对间隔平局加分与局部比例插值；当区间存在 ≥4.5s 静默或现场编曲显著拉长/缩短时，必须锚定局部人声能量孤岛，**绝不做跨静默线性外推**。
4. **20ms 人声 RMS 边界精修、吉他串音门控与短呼号防护**：
   - `align_lyrics.py` 同步读入原始 `chapters_16k\chXX.wav` 计算「分离人声/原音能量差」，自动屏蔽重型摇滚纯器乐前奏/间奏中的吉他残余串音（`voc_db - raw_db < -14 dB` 且原音 `> -20 dB`），避免无 LRC 曲误吸纯器乐前奏；
   - 对紧接在长唱句后的短呼号（`<1.2s` 或 `≤8` 音素，如 `(Hey!)`）开启短呼号尾音保护，禁止向前回拉或中点腰斩前一句拖音；
   - 起音吸附至 `onset_thresh`（前留 `0.06s` 缓冲）；尾音若出现 `>0.40s` 静音则收紧至最后活跃帧 `+0.15s`，尾帧强人声则沿连续活跃帧自然延展，最终强制单调零重叠与 `[0, chapter_dur]` 钳位。
5. **现场改编结构化标注（不破坏 `1:1 idx` 契约）**：
   - **`live_omitted: true`**：经分离人声 + 原音 RMS/ASR 双证确认现场未唱的录音室段落（如砍掉开场副歌、删掉尾声 Coda、黑屏少唱一遍和声），生成 ASS 时跳过。
   - **`live_split_second_part`**：同一官方歌词行中间插入戏剧性长静默（如 21s 完全静默），拆为前后两段独立出字，避免黑屏长时间挂空字幕。
   - **`sfx_events` 瞬态定位**：在 `after_idx` 与 `before_idx` 之间的静默空拍中，用原始音频一阶差分 `np.diff(y)` 的 50ms 滑动平方能量峰值锁定弹舌等瞬态时刻。
   - **`unclaimed_asr` 反向审计**：输出所有未认领且有效音素 ≥7 字的 ASR 片段，专查「现场多唱副歌/即兴加词/跨章节串音」。

### 3.5 含 MC / 幕间剧场次专项工法（With-MC Workflow）

当场次包含成员 MC 谈话、安可致谢、告知环节或幕间朗读剧时，与歌曲段严格分轨并行：

1. **章节分型与噪声判别（`manifest.json`）**：
   - 干净 MC（仅人声与间歇掌声）：标为 `"type": "mc", "noisy": false`，直接送原始 16kHz 音轨听写，**跳过人声分离**以避免削弱轻声笑谈与唇齿气声。
   - 强噪声 MC（带持续 BGM 垫乐或重度欢呼）：标为 `"type": "mc", "noisy": true`，先走本地 780M ROCm `separate_vocals_dml.py --tier fast`（`MDX23C-HQ`，约 25s）剥离背景垫乐，再送 ASR。
2. **MC 极速双遍转写（`Haas-ja-v1.0` Vulkan0 主力 + 切片级 Whisper 混合回退）+ 掌声过滤 + 朗读/念白/谢幕免 VAD**：
   - 常规 MC 谈话默认由 `transcribe_mc_local.py`（`--engine auto`，默认开启 `--hybrid-whisper-fallback`）用 `Haas-ja-v1.0` Q8_0 Vulkan0（失败自动回退 CPU 8T）复用 **官方 `Silero VAD v6.3`** + 300–3400Hz 掌声过滤间隙，将每段严格按 RMS 谷底切至 **`≤10s`**（FastConformer 切段 `>15–20s` 会吞尾句），并自动从 `research/mc_glossary.json` 生成 `Written=Reading` 热词跑双遍（Pass 1 `--timestamps` 拿词级时间轴 + Pass 2 `--keywords` 注入专有名词/当て字读音，规避 `speech.cpp` 互斥限制；6.3 分钟 5 人 MC 实测双遍 ~11s / `~30x RT`、CER `10.91%` vs Whisper `15.74%`）；若个别切片在强欢呼下被 Haas 吞词/稀疏输出（`dur >= 3.0s`、300–3400Hz 人声能量活跃但 `cps < 0.6`），脚本自动懒加载 1 个本地 CPU INT8 `faster-whisper` 仅对异常切片补跑并用更丰富的非幻觉结果替换，在 `mc_review_list.txt` 标注 **`[HYBRID_WHISPER]`**（可按需 `--no-hybrid-whisper-fallback` 关闭，或整章重度持续欢呼时切 `--engine whisper` 复核）；
   - **朗读（`narration`）、短接力念白（`relay`）与谢幕（`curtain_call`）默认直接跳过 VAD**（MyGO 9th 实测开保守 VAD 会漏掉 ~90% 抒情朗读），由 `transcribe_mc_local.py` 自动按 20ms 能量活跃孤岛切至 `≤10s` 直跑，省算力且不截词；低置信度、`[HYBRID_WHISPER]`、VAD 补扫段与命中 `mc_glossary.json` 同音陷阱的条目统一汇总至 **`mc_review_list.txt`**。
3. **演唱会专有名词词表（`research/mc_glossary.json`）与「`ERes2NetV2` 闭集声纹 + `Nemotron` 选择性 Contact Sheet」批量验声优**：
   - `lyrics-researcher` 优先从 `library\glossaries\<band>.json` 继承乐队基础词表，补充本次演出的场馆、主题概念、新歌/告知与旧毛巾名写入 `research/mc_glossary.json`（同时喂给 `Haas --keywords`）。
   - `translator` 直接读取 `mc_glossary.json` + `transcribe_mc_local.py` 转写结果 + 低置信原音切片，完成**口语化规范简体中译、自然断句（单行 ≤28–32 汉字）并清零 `mc_review_list.txt`**。
   - **说话人标注默认走 `diarize_contact_sheet.py --band <band> [--lineup ...]` 闭集声纹选择性复核 + `draft_mc_bilingual.py` 骨架合成与上下文软建议**：结合 `Nemotron-3-Diarization`（~200x RT 检测 `>=2` 人重叠段 `>=0.25s`）与 `voiceprint_manager.py`（`ERes2NetV2` ONNX 句级闭集分类，严格双门限 `top1>=0.85 & margin>=0.30 & dur>=1.0s`），实测盲测跨场可自动锁定 **~60–64% 发言 @ 96–98.4% 精度**并输出 `<mc_id>_speakers.json`，**仅对未自动锁定与标红重叠段抽帧拼 3×5 Contact Sheet（复核帧数直降 `-60%`，70→28 帧 / 5→2 张）**。随后运行 **`draft_mc_bilingual.py --proj-dir <proj> [--band <band>]`** 确定性合并 `mc_asr/<mid>_whisper_mc.json` 与 `preview/mc_contact_sheets/<mid>_speakers.json` 生成 `translations/mc_bilingual.json` 骨架（自动锁定的发言直填 `speaker` 并标 `speaker_locked: true`，不确定/重叠句留空 `speaker` 并保留候选与概率供看图定人名，低置信/Pass-1·Pass-2 分歧句自动标 `needs_text_review: true`，且默认拒绝覆写已有非空 `zh` 译文）；同时在**严格保持 `0.85/0.30` 声纹独占硬锁（绝不篡改未锁定句的 `speaker: ""` 与 `speaker_locked: false`）**前提下，为未锁定句附加只读软建议字段 `suggested_speaker` / `excluded_speakers` / `suggestion_reason`（自我介绍 `self_intro`、呼名排除 + `top1→top2` 晋升 `addressed:<name>->top2`、无重叠且无 Nemotron 换人切点的短间隔连续 `short_gap_continuity`），大幅加速人工审图定人名。对于尚未建库的冷启动乐队（如 Roselia / Togenashi Togeari），脚本自动优雅回退至纯 Nemotron 换人切点 + 22s 保底抽帧 Contact Sheet，首场人工定人名并通过 QA 后运行 `run_pipeline.py --stage archive`（或独立执行 `voiceprint_manager.py enroll --append`）自动反哺入库（仍严禁直接盲信裸 `SPK_XX` 贴人名）。
4. **MC 独立双轨 ASS 样式**：
   - 在 `build_ass_unified.py` 中为 MC 设立独立的 **`MC_JP` / `MC_ZH`**（及成员应援色标 `Speaker_Tag`，同样受 OpenCC `t2s` + 假名阻断 + `PROPER_NOUN_ZH_EXEMPT` + 100% 绑定字体 `cmap` 门禁审计），**不叠加歌曲专用渐变分割线与高潮光效**，让观众一眼区分「正在唱歌」与「成员 MC 谈话」。

---

## 4. 必避踩坑黑名单（全部来自实测血泪教训）

| # | 踩坑红线 | 实测后果与血泪教训 | 正确做法 |
|---|---|---|---|
| **1** | **严禁对唱歌开启 `vad_filter=True`** | `ch02`（重型交响金属）原音丢 **99.7%**（仅剩 3 词）；即使经 `Kim_Vocal_2` 分离人声，开 `vad=True` 仍丢 **~77%**（仅剩 60 词）并诱发幻觉。 | 歌曲 ASR 必须固定 **`vad_filter=False`**；保守 Silero VAD **仅允许用于 MC 口语谈话**。 |
| **2** | **严禁对 `kotoba-whisper-v2.0-faster` 开 `word_timestamps=True`** | 该蒸馏模型仅 2 层 Decoder、缺失 alignment heads，CTranslate2 直接硬崩溃；关词时间戳也更慢（49.94s vs 47.04s）。 | 本地统一使用 **`faster-whisper large-v3-turbo`（INT8 CPU，6.27x RT）**。 |
| **3** | **`faster-whisper` 严禁升级 `av>=16`** | `av 19.0.2` 会触发 `metadata_errors` 崩溃；另 `librosa 1.0.1` 移除 `audioread` 会令部分分离流程报错。 | 强制锁定 **`av<16`**（实测 `15.1.0`），并在 `venv_rocm` 显式安装 `audioread`。 |
| **4** | **严禁裁剪章节 `t=0.0` 开头** | 裁掉前导静音会让相对时间戳整体偏移，极易酿成全局错位事故。 | 只允许用 `ffmpeg -t <trim_sec>` 裁掉**章节末尾**的纯掌声/器乐 Solo，`t=0.0` 严格不动。 |
| **5** | **严禁在 `libass 0.17.5` 直接使用 Windows 可变字体（VF）** | `NotoSansJP-VF.ttf` / `NotoSansSC-VF.ttf` / `NotoSerif*-VF` 默认实例为 `Thin`，`libass`（DirectWrite）即便设 `Bold=-1` 也会退化为极细针脚字体。 | 一律选用**静态字体**（衬线：`Yu Mincho Demibold` + `STZhongsong` + `Palatino Linotype`；无衬线：`Yu Gothic Bold` + `Microsoft YaHei Bold`），并用 `ffmpeg -loglevel verbose` 核实 0 回退。 |
| **6** | **多层柔光字幕严禁依赖 `MarginV` 自动排布** | `libass` 会对 Layer-0 柔光与前景触发碰撞弹跳（collision bump），且不同 `\bord` 粗细导致 `MarginV` 基准偏移约 **3px**。 | 所有多层叠加字幕与装饰一律使用 **`\an2\pos(960, y)`**（或 `\an5`/`\an7` 精确坐标）像素锁定，达到 0.0px 严格重合。 |
| **7** | **装饰符号严禁依赖生僻 Unicode 字符** | 不同系统/安卓播放器字体缺少 `◈`/`─`/`◆` 等几何符号时直接变豆腐块 `□` 或错位。 | 所有菱形、双菱徽章、渐变细线、斜切底板一律用原生 **`\p1`/`\p4` 矢量绘图**实现（`\p4` 坐标 ×8 换亚像素精度），零缺字风险。 |
| **8** | **严禁忽略编码行尾与总时长钳位** | 混杂 LF/CRLF 或无 UTF-8 BOM 会触发部分 Windows 播放器乱码/解析异常；向上取整超视频总时长会造成末尾异常。 | 统一输出 **UTF-8 with BOM + 100% 纯 CRLF**，所有时间向下钳位至 `[0, floor_cs(master_duration)]`。 |
| **9** | **严禁无保护直调阻塞式 Colab 或产出冗余外置字体/`.srt` 交付** | 裸跑长连接 `colab exec` 遇 `412`/`503` 或 WebSocket 断连可白耗 25–30 分钟；额外生成 `_extfonts.ass`、`fonts/` 与 `.srt` 徒增构建与验收负担且日常无需使用。 | 默认歌曲重算力走 **`colab_async_runner.py --task song-pack --gpu-chain L4,A100 --auto-fallback`**（`nohup` + 短轮询 + 180s `exit 42` 熔断/中途断连自动回退本地 780M ROCm ∥ CPU）；用户指定不用 Colab 时零探针直走纯本地；**统一只交付单文件内嵌子集 `[Fonts]` `.ass`**。 |
| **10** | **ASS `\an5`（及非 `\an7`）矢量绘图严禁非零原点（`min_x ≠ 0` 或 `min_y ≠ 0`）** | `libass`（NeoPlayer `mpv` / `mpv-android` / FFmpeg / PotPlayer）对 `\p1`/`\p4` 居中对齐固定按 **`[0, max_x] × [0, max_y]`**（而非 `[min_x, max_x]`）计算！RAS 实测中，分割线两侧红斜线 `ticks` 沿用光翼居中坐标（`x ∈ [2082, 2638]`）导致整体偏右 **`+77px ~ +163px`**，中央红菱芯 `inner_d`（`min_x=26, min_y=18`）偏右下 `+1.6/+1.1px`，左尖角 `chev_l`（`min_x=6`）偏右 `+3px`。 | 所有非 `\an7\pos(0,0)` 的 `\p` 矢量路径（居中分割线刻度、同心菱芯、左右对称尖角等）**必须强制归一化至 `(0, 0)` 原点（`min_x == 0 && min_y == 0`）**；Verifier 必须跑自动断言 `NON_ZERO_ORIGIN_NON_AN7_COUNT == 0`（见 `tool-commands.md` §7.1）并辅以实帧居中像素质心复核。 |
| **11** | **Windows `.ttc` 静态字体合集不可直嵌；MC ASR 会同音误听且 VAD 易漏短喊麦/朗读** | 直接把 `.ttc` 合集（`YuGothB.ttc`/`msyhbd.ttc`/`BIZ-UDGothicB.ttc`/`meiryob.ttc`）送进子集化或 `[Fonts]` 易索引错乱；MC 中 ASR 曾将 `DJ・チュチュ` 听成 `DJ父`、`世界を憑依する` 听成 `世界を表意する`，且保守 VAD 会吞掉短喊麦与 ~90% 抒情朗读。 | `.ttc` 字体必须先经 `fontTools.ttLib.TTCollection` 提取目标索引为独立 `.ttf` 再子集化与内嵌；MC 须配合无 VAD 间隙补扫，`narration`/`relay`/`curtain_call` 默认免 VAD 能量切片，涉及人名/梗/低置信段须结合 `mc_glossary.json` 复听核验。 |
| **12** | **当て字读音副标题严禁混入 `Title_Sub` 等中文样式** | 日文片假名及长音符 `ー`（`U+30FC`，如 `ページ`/`ライン`）混入中文副标题样式既会导致字体缺字/字形割裂，也会直接触发 `ass_core` / `verify_ass_gates.py` 的中文样式假名阻断门禁。 | 为当て字读音单设日文字体样式 **`Title_Reading`**（走静态日文字体），与纯简体中文的 `Title_Sub` / `Title_Credits` / `Speaker_Tag` 严格分轨；中文样式门禁现由 **OpenCC `t2s` + 假名阻断 + `PROPER_NOUN_ZH_EXEMPT`（`燐`）+ 100% 绑定字体 `cmap`** 驱动（不再受限于 1980 GB2312，原生支持 `白金燐子`/`祐天寺若麦`/`远藤祐里香`/`凪都`/`鳰原令王那`）。 |

---

## 5. 独立声学与渲染质检闭环（Verifier Checklist）

> **原则：质检必须独立于对齐与字幕构建执行。** 在 Ave Mujica 实战中，独立 Verifier 首轮即抓出 5 处肉眼难察的真实声学对齐 Bug（含 1 条 8.46s 死寂幻觉条与 4 处 2–6s 提前抢跑/截断）。

### 5.1 格式、编码与文本卫生

- [ ] 最终单文件内嵌 `.ass` 为 UTF-8 with BOM、**100% 纯 CRLF**（`0` 孤立 LF/CR）。
- [ ] `PlayResX: 1920`、`PlayResY: 1080`、`YCbCr Matrix: TV.709`；`0` 越界、`0` 倒序、`0` 同轨重叠、`0` `<0.45s` 过短条。
- [ ] `0` 未转义 `{`/`}` 或非法 ASS 标签、`0` 假名注音/维基残留、`0` 中文字轨非简体或假名漏字（由 **OpenCC `t2s` + 日文假名阻断 + `PROPER_NOUN_ZH_EXEMPT`（`燐`）+ 100% 绑定字体 `cmap`** 联合校验，严格拦截 `東京`/`樂`/`愛` 等繁体与假名，不再受 1980 GB2312 限制，原生放行 `白金燐子`/`祐天寺若麦`/`远藤祐里香`/`凪都`/`鳰原令王那` 等准确专名）。
- [ ] **`0` 非 `\an7` 矢量绘图非零原点**：扫描全部 `\p1`/`\p4` 事件，除 `\an7\pos(0,0)` 外必须严格满足 `min_x == 0 && min_y == 0`（`NON_ZERO_ORIGIN_NON_AN7_COUNT == 0`），彻底杜绝 `libass`/mpv `\an5` 居中装饰向右/向下甩偏。
- [ ] 所有歌名卡/独奏卡/谢幕卡时间戳与 `ffprobe` 章节边界误差 `<0.01s`。

### 5.2 全量歌词 20ms 分离人声 RMS 声学审计

对全部渲染歌词行逐条比对 `chXX_vocals.wav` 的 20ms RMS：

- [ ] **`0` 静音幻觉行**：无任何行满足 `>60% 帧 < -45 dBFS` 或 `p90 < -40 dBFS`。
- [ ] **`0` 超标拖尾/前导静音与内部断层**：常规红线 `lead/trail <= 2.5s`、`internal gap <= 3.0s @ -45 dBFS`；推荐收紧至 **`0 / 0 / 0` @ `>2.0s & -40 dBFS`**。
- [ ] **局部 LRC 偏移突变与无 LRC 曲连片插值区审计**：即便基础 RMS 已是 `0/0/0`，仍必须扫描有 LRC 曲目相对前后锚点突变 `>2.0s` 的行、压缩过短（`<0.8s` 长句）或异常拉长句，以及无 LRC 曲目的连续插值段（RAS 实战首轮在 `0/0/0` RMS 基线下借此抓出多处真实间奏错位、副歌漂移与尾音提前截断）。
- [ ] **合法超长行白名单核实**：持续高音 Belting（如 18–19s）需以 `0.0% silent` 声学证据确认后放行。
- [ ] **`0` 禁区误出歌词**：Opening SE、器乐 Solo、黑屏静默、长间歇、谢幕鼓掌区间内歌词条数严格为 `0`。

### 5.3 真实 MKV `libass` 渲染与视觉抽检

- [ ] 使用 **`preview_theme_frames.py --mode verify --mkv "$MKV" --ass "<FINAL_ASS>" --out "$PROJ\preview\qa_verify.png"`**（或 `ffmpeg -loglevel debug -vf "ass='...'"`，**严禁传 `fontsdir`**）从**真实 MKV** 自动覆盖全部活跃事件类别（歌名卡、常规双语歌词、高潮、耳语/念白、顶部轨/朗读、SFX、MC、谢幕，最多 9 格），1 张拼图完成真帧视觉审图并自动扫描 `Parsed_ass` 回退/缺字告警。
- [ ] 解析 `ffmpeg` stderr，确认全部自定义前缀子集字体 100% 从 `[Fonts]` 内存解码加载，且 **`0` 字体回退 / `0` 缺字（`Glyph not found`） / `0` 解析警告**。
- [ ] 视觉审图（可辅以居中矢量像素质心复核）：核查强光背板可读性、中/日字体字重协调度、分割线与两侧红/霓虹装饰精确居中无甩偏、无行间挤压重叠。
- [ ] **一键独立硬门禁验收（默认 Fail-Closed）**：`verify_ass_gates.py` 现已完整落地 **§5.1（含同轨重叠 + `<0.01s` 章节边界 + OpenCC 简体/假名 + 规则 #10）+ §5.2（20ms 分离人声 RMS 与禁区审计）+ §5.3（严格无 `fontsdir` 内嵌字体校验，自动采样覆盖全部字面与居中分割线质心）+ §5.4（多字面 `cmap`）**；默认 **Fail-Closed**（未传 `--proj-dir` / `--vocals-dir` / `--manifest` / `--max-dur` 时相关段标 `SKIP` 并退出非零，仅局部格式预检时才显式传 `--allow-skip`）。

### 5.4 单文件内嵌 `[Fonts]` 交付、字体子集化（必做）与 TrueType `cmap` 100% 校验

Windows 下 `DirectWrite` 会静默借用系统回退字体掩盖缺字；一旦拷贝到**安卓手机/平板**（`mpv-android`、NeoPlayer `mpv`），任何缺失字符都会立刻变成 `□□□` 豆腐块，而原版中日字体动辄 25–40 MB。本工作流**统一只交付单文件内嵌子集字体 `[Fonts]` `.ass`**（默认与源视频同目录同名；**不再产出外置子集字体版 `_extfonts.ass` / `fonts/` 与 `.srt`**），交付前必须闭环完成：

- [ ] **全字符 TrueType `cmap` 100% 覆盖校验**：用脚本解析每个目标 `.ttf` 的 `cmap` 表，遍历 ASS 每条事件中每个可见字符（重点盯防 `Ⅲ ▽ △ ❖ ↑ ² × ú ‘ ’ “ ” 「 」 — … ·` 及日文新旧字形汉字），确保它真实存在于该事件当前生效的 `.ttf` 字体中。若中/英字体缺某个日文/特殊符号，自动为该字包裹 `\fn<含该字的字体>`。
- [ ] **字体子集化（必做标准步骤）**：若源字体为 Windows `.ttc` 合集（如 `YuGothB.ttc[0]`、`msyhbd.ttc[0]`、`BIZ-UDGothicB.ttc[1]`、`meiryob.ttc[0]`），先用 `fontTools.ttLib.TTCollection` 提取目标索引为独立 `.ttf`；再使用 `fontTools.subset`（`layout_features=['kern','liga','ccmp','locl','mark','mkmk','calt']`）仅保留本场字幕实际出现的字形（保留完整横排度量与字距，丢弃冗余竖排/全字符表）。实测可压减 **95%–96.4%**（Ave Mujica 5 字体 `25.36 MB → 0.92 MB`；RAS 4 字体 `30.20 MB → 1.38 MB`），大幅减小拷贝体积与手机加载耗时。
- [ ] **单文件内嵌 `[Fonts]`（唯一标准交付）**：通过 `embed_fonts_ass.py --theme <band>`（**必须显式指定 `--theme` / `--preset`**，且**拒绝二次处理已含 `[Fonts]` 的 `.ass`**，省略 `--verify-ts` 时自动采样覆盖全部内嵌字面）将子集化后的字体重写全部语言的 OpenType `nameID 1/2/4/6/16/17` 为唯一前缀族名（如 `AM_YuMinchoDB`、`RSW_YuGothicB`），再用 ASS 专用 **6-bit `+33` UUencode（每行 80 字符、无长度前缀字节）**写入 `[Fonts]` 段（整场 90–125 分钟最终单文件 `.ass` 仅 `~2–4.85 MB`）。重命名族名后在 Windows 上用 `ffmpeg -loglevel debug -vf "ass=..."`（**不传 `fontsdir`**）实测，可 100% 证明 `libass` 是从 `[Fonts]` 内存解码加载而非偷读系统字体。

---

## 6. 执行模式选择（单 Agent 优先 vs 轻量 Swarm）与复用指南

### 6.0 何时用单 Agent vs 何时用轻量 `/swarm`（默认单 Agent 优先，按需再开 Swarm）

> **核心原则**：随着 `run_pipeline.py`、`colab_async_runner.py`（预热+流式重叠+多场合批）、`library_manager.py`（63 曲复用 + `fetch-lrc`/`prepare-song`）、统一 ASS 引擎与 Fail-Closed `verify_ass_gates.py` + `preview_theme_frames.py` 落地，**80% 的机械工序已自动化，日常单场严禁无脑拉起旧版 6 角色满编 Swarm**（避免多代理重复读板消耗 3–4 倍额度与触发 429）。

| 场次复杂度 | 推荐执行模式 | 角色配置与理由 |
|---|---|---|
| **1. 常规单场**（5 乐队已定型样式，无 MC 或轻度 MC，过半曲目在曲库内） | **单 Agent 直接跑（默认首选）** | 后台异步跑 `colab`/`extract` 的同时，主控顺手补少量新曲与 MC 翻译；零多代理协调损耗，**省 60%–75% 额度**。 |
| **2. 重度含 MC / 大量未入库新曲单场**（如首做 Roselia / トゲナシトゲトゲ、10+ 首新曲、20+ 分钟长 MC） | **可选 2–3 人极简 `/swarm`**（或单 Agent 分批） | 仅在「大批量长文本精译」与「音频跑批」同时重负载时开启：**`audio-ops` ∥ `translator`**（收尾按需加 1 名只读 `verifier`），**不再满编 6 人**。 |
| **3. 双日联产（DAY1 + DAY2）或新乐队从零开发矢量插件** | **3–4 人轻量 `/swarm`** | 双日翻译量翻倍（配合 Colab `--proj-dirs` 单会话合批），或需并行开发 `library/themes/plugins/<band>_fx.py` 与跑音频/校译时，隔离上下文收益明显。 |

- **单 Agent 视觉审图保质省额技巧**：§5.1–§5.4 硬指标已由 `verify_ass_gates.py` 全自动 Fail-Closed 把关；需要看 **MC 精简 Contact Sheet** 或 **`preview_theme_frames.py --mode verify` 的 1 张 3×3 终检总览图**时，避免把高清大图直接读进已很长的主对话（防 TTFT 飙升与缓存失效），仅针对这 1–2 张图临时委派一次轻量只读看图任务返回纯文本结论即可。

### 6.1 角色分工与文件独占边界（开启 Swarm 时按需裁剪，勿默认满编）

每名代理只写自己独占目录，杜绝并发写冲突；交接契约全基于 JSON Manifest 与原子落盘：

| 角色 | 独占写入目录 | 核心职责与交付物 |
|---|---|---|
| **`lyrics-researcher`** | `research/` | **开场优先全网检索本场现成字幕**（命中则交由用户决定直接复用精修还是重做）；核验演出/BD 信息与章节映射（`setlist.json`），收齐官方日文歌词、靠谱中译参考、LRCLIB `.lrc`，标记异常章节；**含 MC 场次同步整理 `mc_glossary.json`**（成员/角色/昵称/巡演专词）。 |
| **`audio-engineer`** | `audio/`, `tools/` | 样本精确拆轨、声学分段+人工关键帧视觉核实，并用 `init_manifest.py` 确定性合成并校验 `audio/manifest.json`；**默认调度 `colab_async_runner.py --task song-pack --gpu-chain L4,A100 --auto-fallback` 完成全曲 `MelBand-RoFormer ov=2` + CUDA FP16 Whisper + Stage 1.5（用户禁用 Colab 时直走本地 780M ROCm `separate_vocals_dml.py`）**；含 MC 场次同步完成本地 `Haas` Vulkan0 双遍转写 + `diarize_contact_sheet.py` 并输出 `mc_review_list.txt` 与 `*_speakers.json`。 |
| **`translator`** | `translations/` | 歌曲简体中文精校与单行限宽，`1:1` 校验 `align_ja/`，补充当て字 `sung_ja`、特殊唱段标注、`sfx_events` 及双语 `title_cards.json`；**含 MC 场次先跑 `draft_mc_bilingual.py` 合并 `mc_asr/*_whisper_mc.json` + `*_speakers.json` 生成骨架（保护已有 `zh` 译文），再依据 `mc_glossary.json` + 复听低置信切片与选择性 Contact Sheet 完成口语化精译并清零 `mc_review_list.txt`**（零外部翻译 API）。 |
| **`aligner`** | `align/` | 默认直接消费 Colab `song-pack` 已完成 Stage 1.5 落盘的 `align/asr/chXX_asr.json` + `audio/vocals_16k/chXX_vocals.wav` 跑 Stage 2 音素 DP + 20ms RMS 精修（纯本地模式下担任本地 CPU INT8 2 进程 ASR + Stage 1.5 消费者），输出 `chXX_aligned.json` 与 `alignment_report.json`；MC 章同步做静音边界收紧与重叠消除。 |
| **`ass-builder`** / **`fx-designer`** | `output/`, `preview/` | 静态字体审计，**在让用户选样式前主动在真实视频帧上渲染静态截图 PNG 示例**（严禁出示例 MP4），待用户看图拍板后再用 `build_ass_unified.py` + `embed_fonts_ass.py --theme <band>` 生成终版双轨特效并**输出唯一单文件内嵌 `[Fonts]` `.ass`**（不生成外置字体版或 `.srt`）。 |
| **`verifier`** | 只读全仓（临时图用完即删） | 零耦合独立质检：运行 `verify_ass_gates.py --proj-dir <proj>`（默认 Fail-Closed）覆盖 §5.1 编码/同轨重叠/章节边界/OpenCC 简体/规则 #10、§5.2 全量 20ms 分离人声 RMS 与禁区审计、§5.3 无 `fontsdir` 内嵌字体与质心复核、§5.4 多字面 `cmap`，叠加无 LRC 深度漂移审计与 MC 说话人复核闭环；发现问题直接派回 `@aligner` / `@translator` / `@fx-designer` 闭环重验。 |

### 6.2 标准混合 / 纯本地并行流水节奏（兼容无 MC / 含 MC，支持 `run_pipeline.py` 看板编排）

> 可随时运行 **`run_pipeline.py --proj-dir "$PROJ" --stage status`** 查看各环节 `done/total` 进度看板与下一步推荐命令，并按阶段幂等执行 `ingest` / `audio` / `mc` / `align` / `build-verify` / `archive`（其中 Stage 5 `archive` 在 `align/mc_aligned.json` 与音频源齐全时自动串联 `voiceprint_manager.py enroll --append`，冷启动乐队一键反哺声纹库）。

```text
Phase 0.1 (先搜现成字幕)   : 全网搜现成字幕 || [唯一允许并行] 可选 colab_async_runner.py --task warmup (--idle-timeout-sec 600；搜索结果出来前严禁执行其他任何工序)
Phase 0.2 (出结果后再启动) : [命中复用精修] 若无需分离/ASR 则立即停掉已热机 Colab -> 仅按需选样式并校译精修
                             [确认自制] preview_theme_frames.py --mode style (10s 3格确认图) || 只读准备(ffprobe/曲库lookup)
                             -> 拍板后 Stage 1 拆轨(ingest) & lyrics-researcher(fetch-lrc/prepare-song/MC词表)
Phase 1 (重算力+MC+精译)   : [默认 Colab Pro] colab_async_runner.py --task song-pack (--session <id> --reuse-session 或多场 --proj-dirs <d1> <d2> --gpu-chain A100,L4; 内置 bootstrap || encode/upload 流式 .ready 重叠 + --auto-fallback)
                             [禁用 Colab / 熔断回退] 780M ROCm MDX23C-HQ fast ==> CPU INT8 2进程并发ASR -> 本地 recover_asr_gaps.py
                             || 本地同步跑 MC (Haas Vulkan0 双遍 + 切片级 Whisper 混合回退 + ERes2NetV2 Contact Sheet + draft_mc_bilingual.py 软建议) || translator (歌曲精校/sung_ja/歌名卡/MC精译)
Phase 2 (并行)             : aligner (全场Stage 2音素DP/RMS精修 + MC时间轴收紧) || fx-designer (按已确认示例方案双轨构建单文件内嵌[Fonts].ass)
Phase 3 (闭环+归档)        : verifier (verify_ass_gates.py Fail-Closed + preview_theme_frames.py --mode verify 无fontsdir 9格视觉QA) -> 仅交付单文件内嵌[Fonts].ass -> run_pipeline.py --stage archive (曲库归档 + 自动串联声纹 enroll --append)
```

### 6.3 提速优化清单（默认 Colab Pro 歌曲整包 · 纯本地零探针兜底）

1. **永久曲库 + 5 乐队统一工具库秒级复用 + 新曲速通助手（省 ~20–25 分钟，0 算力点）**：通过 `library_manager.py` 直接命中 `library\` 中已归档的同乐队精校曲（63 曲）、5 乐队词表与主题配置（`ave_mujica`/`raise_a_suilen`/`mygo`/`roselia`/`togenashi_togeari`）及 10 名 VA 闭集声纹（MyGO + RAS）；未入库新曲用 `library_manager.py fetch-lrc` 批量抓取 LRCLIB `.lrc`、`prepare-song --strict` 一键 1:1/OpenCC 校验并生成双语 JSON + `align_ja/`；待 Phase 0.1 现成字幕搜索结果出来并确认继续后，同乐队沿用既有主题时 Phase 0.2 用 `preview_theme_frames.py --mode style` 10 秒直出 1 张 3 格确认图，并在等待拍板时并行跑 `ffprobe`/`lookup`（搜索结果出来前严禁抢跑）。
2. **双日 / 多场巡演联产契约（省 40%–50% 词曲重复劳动 + `--proj-dirs` 单会话共享）**：同巡演 DAY1 + DAY2 联产时，共享根目录 `research/`（词表、全唯一曲目原词与 LRC）与 `translations/songs/`（`prepare-song --dual-day-songs`，20 首唯一曲目只校译一次、只做一次当て字 `sung_ja`），按分场隔离 `day1/` 与 `day2/` 独立时间轴、OCR、MC 与最终 `.ass`；**若一次连跑 ≥2 场且未禁用 Colab，开跑前必须主动提醒用户是否切换 `--gpu-chain A100,L4` 并直接用 `--proj-dirs <day1> <day2>` 在单会话内共享依赖与模型批跑全部场次（省 ~8–10 分钟）**；所有耗时脚本支持断点续跑，可用 `run_pipeline.py --stage status` 随时总览进度。
3. **默认 Colab Pro `song-pack` 流式重叠 + 预热复用 + 纯本地模式 `fast_lrc_check` 省时**：
   - **默认 Colab 模式**：内置 **`bootstrap ∥ encode/upload` 流式 `.ready` 队列重叠**（t=0 立刻并发装依赖/预拉模型与本地 44.1kHz 16-bit FLAC 预裁上传，零上传空烧），可在 Phase 0.1 搜现成字幕时即作为唯一允许并行的后台工序启动 `--task warmup --idle-timeout-sec 600`（若命中现成字幕转精修且无需分离/ASR 则立即停机；走自制则在拆轨完成后以 `--session <id> --reuse-session` 秒接）；远端 L4/A100 一次性跑完全曲 `MelBand-RoFormer (ov=2)` + CUDA FP16 `large-v3-turbo` + 同源 Stage 1.5（跳过本地 `fast_lrc_check`，单场 ~10–12 分钟 / ~0.4 CU，同时本机 CPU/780M 完全空闲可全速跑 MC 与校译）；
   - **纯本地模式（用户禁用 Colab 时）**：`extract_and_analyze_chapters.py` 对 `pcm_*` 音轨直切并先吐前 4 章，**始终全曲跑本地 780M ROCm `MDX23C-HQ` 分离（约 27s/首，产出 `vocals_16k/chXX_vocals.wav` — 契约 4A 必选前提）**；随后对带 `.lrc` 曲目跑 `fast_lrc_check.py`（`±1` FFT 20ms RMS 全局粗锁 + 前/中/后 3×15s 窗内中位数音素验真 + Gate 4 起止 RMS 门禁叠加原音吉他 `bleed_mask`，严卡 `spread≤0.60s`）并传 `--fast-lrc-report` 给 `run_asr_batch.py`，放行曲目**仅跳过全首 CPU Whisper 与 Stage 1.5（绝不跳过人声分离）**，直接由 `align_lyrics.py` 自动消费 `fast_lrc_report.json` 做 LRC 平移 + 20ms RMS 精修与声学自检。
4. **MC 切片级 Haas+Whisper 混合回退 + 闭集声纹选择性 Contact Sheet + 上下文软建议（保持歌曲 `beam_size=5`）**：常规 MC 默认走 `transcribe_mc_local.py`（`Haas-ja-v1.0` Vulkan0 双遍 ~30–33x RT + `Silero v6.3` + 掌声过滤 + 默认开启 `--hybrid-whisper-fallback` 对强欢呼吞词异常切片按需懒加载 CPU Whisper 补救并标 `[HYBRID_WHISPER]`，整章极端欢呼仍可 `--engine whisper`），`narration`/`relay`/`curtain_call` 免 VAD 能量切片；`diarize_contact_sheet.py --band <band>` 以 `ERes2NetV2` 严格门限（`0.85/0.30 & >=1.0s`）自动锁定 ~60–64% 发言并削减 `-60%` 人工看图量，再由 `draft_mc_bilingual.py --band <band>` 确定性合并骨架并为未锁定句生成不篡改硬锁的只读软建议（`self_intro` / `addressed->top2` / `short_gap_continuity`）；歌曲 ASR（无论 Colab FP16 还是本地 INT8）保持 `beam_size=5`、`vad_filter=False`（实测不要改 `beam_size=1`）。
5. **统一可扩展乐队构建前硬断言 + 1 图视觉 QA + 单文件交付 + 自动归档反哺（消除返工轮次）**：
   - `ass_core.py` + `build_ass_unified.py` + `embed_fonts_ass.py` 内置 `NON_ZERO_ORIGIN_NON_AN7_COUNT == 0`、`max_delta < 0.01s`、`0` 假名注音、`0` 非简体/假名漏字（**OpenCC `t2s` + 假名阻断 + `PROPER_NOUN_ZH_EXEMPT` (`燐`) + 100% 绑定字体 `cmap`**，含 `Speaker_Tag`）、`0` VF 字体硬门禁，不合格直接阻断出片；`embed_fonts_ass.py` 必传 `--theme` 且拒绝重复内嵌已有 `[Fonts]` 的 `.ass`；交付收敛为唯一单文件内嵌 `[Fonts]` `.ass`，`verify_ass_gates.py --proj-dir <proj>` 默认 **Fail-Closed** 一键完成 §5.1–§5.4 完整验收（局部格式检查才传 `--allow-skip`），叠加 `preview_theme_frames.py --mode verify` 1 张无 `fontsdir` 真帧拼图收尾；完工后运行 `run_pipeline.py --stage archive --band <band>` 一键归档新曲进 `library\` 并为冷启动乐队自动串联 `voiceprint_manager.py enroll --append`，定期跑 `library_manager.py doctor` 与 `python -B -m unittest discover -s tests` 巡检。
   - **新乐队扩展契约（零核心代码修改）**：纯配置新乐队只需在 `library/themes/<band>.json` 声明 `"aliases"`、`"min_anim_dur_ms"`、`"actor_fallback_chapter"` 与声明式 `"custom_vector"` `vector_specs`（自动经 `ass_core.normalize_p_zero` 归一零原点）；需要定制参数化 `\p4` 几何时，只需在 `library/themes/plugins/<band>_fx.py` 放入外置插件，使用 `@register_divider` / `@register_speaker_badge` / `@register_title_card` 注册并调用 `ass_core.normalize_p_zero`（详见 [tool-commands.md](references/tool-commands.md)）。
6. **实测已排除 / 限用的路线（勿重复踩坑）**：
   - **780M ROCm GPU 跑 Whisper (`openai-whisper` / `transformers` FP16)**：同输入实测仅 `2.6–5.4x RT`，全面慢于 Zen4 AVX-512 INT8 `faster-whisper`（`6.0–8.0x RT`），**切勿用 ROCm GPU 替代 CPU 跑 Whisper**；`venv_rocm` 仅用于本地人声分离（常规 `MDX23C-HQ` `7.2–8.35x RT` 与难曲 `MelBand-RoFormer Kim FT2-bleedless` `1.91x RT`）。
   - **Google Colab Pro 调用规范（严禁裸用阻塞长连接，必须走 `colab_async_runner.py`）**：已升级 `google-colab-cli` 至官方 **`v0.8.0`**，通过 `colab_async_runner.py --task song-pack --gpu-chain L4,A100 --auto-fallback`（`nohup` + JSON 状态短轮询 + 15 MB SHA-256 分片传输 + 3 分钟 `exit 42` 熔断/中途断连自动回退本地全套）成为默认歌曲算力主力；禁止在未挂熔断与逐首落盘的情况下裸跑长连接 `colab exec`。
   - **`dena-ai/Haas-ja-v1.0-dialogue`（已实测排除）**：2026-11-29 转换 Q8_0 GGUF 后与 Stock `Haas-ja-v1.0` 及 Whisper 盲测对比，常规 MC 退化 `+4.73pp`（`18.27%` vs `13.54%`，漏删增 3.7 倍），强欢呼安可 MC 暴跌至 **`46.04%–50.00%` CER**（相对 Whisper 落后 `+21..+27pp`，漏掉 ~30% 整句），根因系 DeNA 将 ~10% 纯噪声训练为输出空串 `""`，导致高混响欢呼现场严重过度抑制。
   - **`Haas-616M-ja-v1.0-live-mc-Q8_0.gguf`（1B LoRA 实验结论，模型已清除）**：Colab Pro L4 上用 MyGO DAY1 + RAS 2 场（792 句 + 41 段纯欢呼动态混噪 + 240 句 FLEURS 防遗忘）微调并盲测 DAY2，常规 MC `ch04` Pass-1 达 **`11.57%–11.94%`** 略胜 Stock，强欢呼漏删降 `-30.5%`，但仍落后 Whisper（`23.36%`）`+7.2..+8.1pp` 且默认 `α=2.0` 热词受 `!` 触发误抬——**生产默认锁死 Stock `Haas-616M-ja-v1.0-Q8_0.gguf`（常规 MC 33x RT + 最高词表命中），重度持续欢呼安可 MC 直接用 `--engine whisper` 回退，无需再重复微调**。
   - **`Qwen3-ASR-1.7B-hf + Qwen3-ForcedAligner-0.6B-hf`（含 MC 与歌曲）**：歌曲在 RAS 15 首摇滚现场 15/15 全崩；2026-11 实测 MyGO 180s 安可 MC 上合计 `2.78x RT`（慢于 CPU `faster-whisper` `4.08x RT`），且 `ForcedAligner` 在掌声下首句塌缩为 `0.00-0.00s`（-80 dB）、`元気ですか`/`四階まで` 漂移 `+3.7s`，`1.7B` 还会把 `広いね` 幻听为 `ヒロインね`——**已永久排除**。
   - **向 `BatchedInferencePipeline` 手动传 `TEN-VAD` `clip_timestamps`**：单帧 VAD F1 虽微升（`0.916 vs 0.902`），但手动传 `clip_timestamps` 会绕过 `faster-whisper` 内置 `collect_chunks` 静音剪裁合批，端到端反降至 `1.98–3.55x RT` 并因掌声间隙诱发 9 连循环幻觉；**必须保留原生 Silero `BatchedInferencePipeline`**。
   - **`Haas-ja-v1.0` 用于歌曲对齐（已实测排除作为歌曲主力，仅限 MC）**：2026-11-28 实测 Ave Mujica「Exitus」4 首高难金属曲与 MyGO 2 首摇滚曲，尽管 780M Vulkan0 高达 `82–106x RT`，但在英文混唱曲（`ch16 ‘S/’ The Way`）匹配率从 `68.8%` 跌至 `41.7%`（18 句 >1s 错位）、纯日金属 `ch02`/`ch06` CER 显著恶化，且 TDT 解码器在长拖音上存在 `+330..+570ms` 系统滞后（即便 2-pass 重叠滑窗 + 扣 `-350ms` 仍落后 Whisper 200–300ms 中位精度，且歌曲 CPU Whisper 与 780M 分离并行不占关键路径）；**全部歌曲永久锁死 CPU `faster-whisper large-v3-turbo` INT8**。
   - **`NVIDIA-NemotronLabs-RE-USE-laughter` 前置去混响 + `Nemotron-3-Diarization` 盲贴人名**：`RE-USE-laughter` 仅 `1.21x RT` 且抹平女声优音色，令 MyGO 180s MC 分离准确率从 `58.9%` 暴跌至 `44.0%`（明确排除）；`Nemotron-3-Diarization` 裸跑虽高达 `178–219x RT` 且较旧 `sherpa-onnx`（44.6%/45.9%）跃升至 `66%–75%`（18.9 分钟 `ch23` 仍只聚出 4/5 人，吞并青木阳菜；官方 `NeMo-Speech.cpp --offline` 真全局注意力同样无解），故**只用于 `diarize_contact_sheet.py` 5 秒换人抽帧，绝不盲贴成员名**。
   - 780M Vulkan `CrispASR`：`Qwen3-ASR Q4_K` 缺日语词时间戳、`whisper.cpp q5_0` 长前奏严重幻觉、`ReazonSpeech v2` 强制 VAD 会吞金属歌声。因此本地歌曲统一锁定 CPU `faster-whisper large-v3-turbo` INT8，MC 锁定 `speech.cpp` 780M Vulkan0 `Haas-ja-v1.0` 双遍引擎。

### 6.4 如何调用本 Skill 与参考文档

- **按需引用**：保持在 `<TOOL_ROOT>\`，新对话开场直接说明：`使用这个SKILL：<TOOL_ROOT>` 并附上演唱会视频路径即可。
- **附带参考文档**：
  - 实战复盘、5 大真实对齐 Bug 排错模板与 Ave Mujica「方案 A · 绯月歌剧」完整特效配方 → [ave-mujica-exitus-case-study.md](references/ave-mujica-exitus-case-study.md)
  - 可直接复制执行的环境头、命令行与 Python 核心片段 → [tool-commands.md](references/tool-commands.md)
