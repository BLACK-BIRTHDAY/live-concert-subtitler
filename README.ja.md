# Live Concert Subtitler

[简体中文](README.md) | [English](README.en.md) | **日本語**

> **日本のライブ Blu-ray（BD / MKV）向け・音響検証済みバイリンガル ASS 特効字幕ワークフロー＆CLI ツールキット**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)

90〜150 分クラスのロック／バンド／声優ライブ BD（爆音伴奏、ライブ特有の尺カット・アレンジ、複数人リバーブ環境の MC、朗読劇、アンコールを含む公演）での実戦検証を通じて構築した、エンドツーエンドの字幕制作ワークフロー、25 本のモジュール化 Python スクリプト、および 62 件の単体テスト一式です。単体 CLI として段階的に実行することも、`SKILL.md` を AI コーディングエージェント用スキルとして読み込ませて運用することもできます。

> [!NOTE]
> **著作権・プライバシーに関する注意**：本公開リポジトリに含まれるのはワークフロー仕様、スクリプト、単体テスト、5 バンド分のテーマ・用語集テンプレートおよび声優ロスター定義のみです。著作権で保護された歌詞 JSON・LRC ファイル、学習済み話者声紋ベクトル（`.npz`）、大容量モデル重みは一切含まれていません。なお、`SKILL.md` および `references/` の本文は主に中国語で記述されています。

---

## なぜライブ全編をそのまま Whisper に投げないのか？（設計思想）

1. **音響特性に応じた分割統治**：ギターウォール、ドラム、長いイントロ、歓声が重なるライブ音源を丸ごと ASR にかけると大規模なハルシネーションやタイムスタンプドリフトが発生します。本パイプラインはチャプターを以下に分けて処理します：
   - **インスト／Opening SE／ソロパート**：ASR ゼロ（タイトルカードのみ生成）。
   - **楽曲パート**：ボーカル分離 ＋ 公式歌詞（当て字・義訓対応）の音素強制アライメント ＋ Stage 1.5 ボーカルエネルギー孤島再スキャン ＋ 20ms RMS 境界精密化。
   - **MC パート**：ローカル `Haas-ja-v1.0`（`speech.cpp`）による 2 パス ASR（用語集ホットワード注入）＋ 大歓声区間のみの遅延 CPU Whisper ハイブリッド補完 ＋ 閉集合 `ERes2NetV2` ONNX 声紋分類＆選択的 3×5 コンタクトシート確認。
   - **朗読・語り・カーテンコール**：VAD 無効のエネルギー区間切り出し（保守的な VAD による抒情朗読の ~90% 欠落を防止）。
2. **当て字・義訓歌詞の音素強アライメント**：公式歌詞では漢字表記と実際の歌唱音（例：`天球 → そら`、`運命 → さだめ`）が異なるケースが多発します。`sung_ja` 読み補助、`SudachiPy`（`SplitMode.C`）による形態素読み変換、半大域音素 DP、20ms RMS 微調整、および原音対比によるギター被りマスク（`bleed_mask`）を組み合わせ、ライブ特有のカットやロングトーン・アドリブを正確に捕捉します。
3. **環境非依存のシングルファイル納品（豆腐文字ゼロ）**：Windows の DirectWrite は欠落文字をシステムフォントで暗黙フォールバックするため、スマホ・タブレット（`mpv-android` / NeoPlayer）で `□□□` と文字化けする原因になります。本ツールチェーンは文字種ゲート（OpenCC ＋ 仮名チェック）、バインド済みフォント `cmap` 100% カバレッジ検証、フォントサブセット化（約 95% 削減）、`[Fonts]` 埋め込み単一 `.ass` 出力、および `fontsdir` 無効化状態の FFmpeg 実フレーム検証（Fail-Closed）を強制します。
4. **完全ローカル／Colab ハイブリッドの柔軟な切替**：NVIDIA GPU なし環境での完全ローカル実行（AMD iGPU ROCm / DirectML ボーカル分離 ＋ CPU AVX-512 `faster-whisper` ＋ Vulkan `speech.cpp`）に加え、`colab_async_runner.py` 経由で重い全曲 `MelBand-RoFormer` ＋ FP16 Whisper を Colab Pro にオフロードすることも可能です（`bootstrap || エンコード・転送` の並列オーバーラップ、`--task warmup`、複数公演バッチ `--proj-dirs`、3 分タイムアウト時のローカル自動フォールバック搭載）。

---

## 全体アーキテクチャ

```mermaid
flowchart LR
    P01["Phase 0.1: 既存字幕を検索\n(結果が出るまで他工程は実行禁止)"] -->|"続行確定"| P02["Phase 0.2: 実フレーム10秒スタイル確認画像 + 読取準備"]
    P01 -. "唯一許可の並列 (--task warmup；既存流用時は停止)" .-> COLAB
    P02 --> S1["Stage 1: チャプター分割・音響解析 ＋ init_manifest"]
    S1 -->|"楽曲"| COLAB["標準 Colab song-pack (RoFormer + Whisper + Stage 1.5)\nまたはローカル ROCm 分離 + fast_lrc_check + CPU Whisper"]
    S1 -->|"MC / 朗読"| MC["Haas 2パス + スライス単位 Whisper 補完\n+ ERes2NetV2 コンタクトシート + 話者候補ヒント"]
    COLAB --> ALIGN["Stage 2: 音素 DP + 20ms RMS + bleed_mask"]
    MC --> ALIGNMC["MC 無音詰め & 重複解消"]
    ALIGN --> BUILD["Stage 3: build_ass_unified (拡張可能プラグイン)"]
    ALIGNMC --> BUILD
    BUILD --> EMBED["embed_fonts_ass (.ttc 展開 + cmap + サブセット [Fonts])"]
    EMBED --> VERIFY["Stage 4: verify_ass_gates (Fail-Closed §5.1-§5.4)\n+ preview_theme_frames 9分割実フレーム QA"]
    VERIFY --> ARCHIVE["Stage 5: 楽曲アーカイブ + 声紋自動追加登録"]
```

---

## ディレクトリ構成

```text
live-concert-subtitler/
├── SKILL.md                          # メインワークフロー仕様・実測地雷ブラックリスト（中国語）
├── references/
│   ├── tool-commands.md              # CLI リファレンス、manifest スキーマ＆新バンド拡張ガイド（中国語）
│   └── ave-mujica-exitus-case-study.md # 初期単独公演ケーススタディ（履歴リファレンス・中国語）
├── scripts/                          # 25 本のモジュール化 Python スクリプト
│   ├── lcs_common.py                 # 共通パス解決・環境隔離・Manifest ヘルパ・アトミック I/O
│   ├── lib_phonetic.py               # Sudachi / ローマ字音素正規化＆アンカー付きハルシネーション除去
│   ├── lib_rms.py                    # 16kHz 読込・20ms RMS 包絡・ギター被り bleed_mask
│   ├── lib_lrc.py                    # LRC パーサ（複数タイムタグ・BOM・[offset:]・対訳重複除去）
│   ├── extract_and_analyze_chapters.py # MKV チャプター抽出（RF64 >4GiB 対応）＆ 1 秒音響プロファイル
│   ├── init_manifest.py              # audio/manifest.json の決定的生成＆スキーマ検証
│   ├── separate_vocals_dml.py        # ローカル ROCm / DirectML 階層型ボーカル分離
│   ├── fast_lrc_check.py             # ±1 FFT 20ms RMS + 3×15秒プローブによるローカル高速判定
│   ├── run_asr_batch.py              # CPU INT8 faster-whisper 並列バッチ実行
│   ├── recover_asr_gaps.py           # Stage 1.5：20ms ボーカルエネルギー孤島再スキャン
│   ├── transcribe_mc_local.py        # MC：Silero VAD v6.3 + Haas Vulkan0 2パス + ハイブリッド Whisper
│   ├── voiceprint_manager.py         # 3D-Speaker ONNX 閉集合声紋登録・分類・交差検証
│   ├── diarize_contact_sheet.py      # Nemotron 重複区間検出 + 声紋フィルタ付きコンタクトシート生成
│   ├── draft_mc_bilingual.py         # MC 文字起こし＆声紋結果の統合 ＋ 文脈ベース話者サジェスト
│   ├── align_lyrics.py               # 歌詞音素半大域 DP + 20ms RMS 微調整 + ライブ改変ハンドリング
│   ├── align_mc.py                   # MC 単語境界スナップ＆全体重複解消
│   ├── ass_core.py                   # ASS 基底処理・文字種ゲート・Rule #10 原点ゼロ検証
│   ├── build_ass_unified.py          # データ駆動型 ASS ビルダー（プラグイン登録＆ custom_vector）
│   ├── embed_fonts_ass.py            # .ttc 展開・cmap 100% 検証・サブセット化＆ [Fonts] 埋め込み
│   ├── verify_ass_gates.py           # Fail-Closed §5.1–§5.4 品質ゲート ＋ fontsdir なし FFmpeg 検証
│   ├── preview_theme_frames.py       # スタイル確認（3分割）＆ 最終見た目 QA（9分割）一発生成
│   ├── run_pipeline.py               # 進捗ダッシュボード（`status`）＆冪等ステージ実行オーケストレータ
│   ├── colab_async_runner.py         # google-colab-cli 非同期ラッパ（warmup/並列/複数公演バッチ）
│   ├── train_haas_lora_colab.py      # 任意利用：Colab 上での Haas-ja LoRA 学習＆ GGUF エクスポート
│   └── library_manager.py            # 楽曲・用語集管理、LRCLIB 取得、1:1 準備＆ `doctor` 診断
├── library/
│   ├── themes/                       # 静的フォント＋ベクターテーマ定義 5 種（動的 `aliases` / `custom_vector` 対応）
│   ├── glossaries/                   # 5 バンドの MC 固有名詞・愛称・ASR 同音誤変換リスト
│   ├── voices/bands.json             # バンド・声優ロスター定義（世代別 `--lineup` フィルタ対応）
│   └── index.json                    # テンプレート用インデックス
└── tests/                            # 標準ライブラリ unittest 回帰テスト 62 件（オフライン実行可能）
```

---

## セットアップ＆クイックスタート

### 1. 動作要件
- **Python 3.12**（`uv` 推奨）
- **FFmpeg / FFprobe**（`libass` 有効ビルド）
- **静的フォント（Static Fonts）のみ使用**：`libass` + Windows DirectWrite 環境では可変フォント（VF）のウェイトが Thin に崩れるため厳禁

### 2. インストール

```bash
git clone https://github.com/BLACK-BIRTHDAY/live-concert-subtitler.git
cd live-concert-subtitler

python -m venv venv
# Windows: venv\Scripts\activate  |  Linux/macOS: source venv/bin/activate
pip install -r requirements_venv.txt
```

- **ローカルボーカル分離用環境（任意）**：別 venv に `requirements_venv_rocm.txt`（`audio-separator` ＋ ROCm / DirectML / CUDA 版 PyTorch）を導入してください。
- **任意オフライン／MC 推論モデル**（`<TOOL_ROOT>/models/` および `<TOOL_ROOT>/bin/speech/` に配置）：
  - 楽曲 ASR：`faster-whisper-large-v3-turbo`（`HF_HOME` 配下にキャッシュ）
  - MC 高速 2 パス ASR＆話者区間検出：[`nyosegawa/speech.cpp`](https://github.com/nyosegawa/speech.cpp) ＋ [`Haas-ja-v1.0-GGUF`](https://huggingface.co/sakasegawa/Haas-ja-v1.0-GGUF) ＋ [`Nemotron-3-Diarization`](https://huggingface.co/nvidia/Nemotron-3-Diarization) GGUF
  - MC 閉集合声紋（ONNX）：3D-Speaker `ERes2NetV2` / `CAM++`
  - MC VAD：`silero_vad_v6.3.onnx`

### 3. ヘルスチェック＆単体テスト実行（モデル不要）

```bash
# 全 62 件の単体テストを実行（ネットワーク・動画ファイル不要）
python -B -m unittest discover -s tests -v

# パッケージ、テーマフォント、用語集、インデックス整合性を一括診断
python -B scripts/library_manager.py doctor
```

### 4. 標準シングル公演の実行手順

別ディレクトリから実行する場合は環境変数 `LCS_TOOL_ROOT` を設定できます（未設定時はリポジトリルートを自動検出）。詳細は [references/tool-commands.md](references/tool-commands.md) を参照してください：

```bash
# 0. Phase 0.2（Phase 0.1 の既存字幕検索が完了してから実行）：実動画フレームから 3 分割スタイル確認画像を即座に出力
python -B scripts/preview_theme_frames.py --mode style --mkv "/path/to/concert.mkv" --band mygo --out "/path/to/proj/preview/style_confirm.png"

# 1. チャプター音声抽出・音響解析・manifest.json 生成
python -B scripts/run_pipeline.py --proj-dir "/path/to/proj" --mkv "/path/to/concert.mkv" --band mygo --stage ingest

# 2. 進捗ダッシュボードの確認
python -B scripts/run_pipeline.py --proj-dir "/path/to/proj" --stage status

# 3. 楽曲パイプライン（--mode colab / --mode local）・MC・アライメント実行
python -B scripts/run_pipeline.py --proj-dir "/path/to/proj" --band mygo --mode local --stage audio
python -B scripts/run_pipeline.py --proj-dir "/path/to/proj" --band mygo --mkv "/path/to/concert.mkv" --stage mc
# （translations/ 配下の歌詞・MC 翻訳校閲後）
python -B scripts/run_pipeline.py --proj-dir "/path/to/proj" --band mygo --stage align

# 4. ASS 統合ビルド ＋ サブセットフォント埋め込み ＋ Fail-Closed 検証 ＋ 9 分割 QA 画像
python -B scripts/run_pipeline.py --proj-dir "/path/to/proj" --band mygo --stage build-verify
python -B scripts/preview_theme_frames.py --mode verify --mkv "/path/to/concert.mkv" --ass "/path/to/proj/output/concert.ass" --out "/path/to/proj/preview/qa_verify.png"
```

---

## 新規バンドのテーマ＆カスタムベクター拡張（コアコード改変不要）

`ass_core.py` や `build_ass_unified.py` にバンド名をハードコードせずに拡張できます：
1. **JSON 設定のみで追加**：`library/themes/<new_band>.json` を作成し、`"aliases"`（自動動的解決）、静的フォント設定、スタイル、および宣言的 `"custom_vector"` `vector_specs`（`ass_core.normalize_p_zero` により `\an5` ズレ防止の `(0, 0)` 原点正規化を自動適用）を定義します。
2. **専用パラメトリック `\p4` プラグイン**：`library/themes/plugins/<band>_fx.py` を配置し、`@register_divider` / `@register_speaker_badge` / `@register_title_card` デコレータと `ass_core.normalize_p_zero` を使うだけで自動ロードされます。

---

## 主な実戦地雷リスト（抜粋）

- **歌唱音声に `vad_filter=True` を使わない**：ヘヴィロック／メタル公演では歌詞の 77%〜99.7% が欠落します。
- **`faster-whisper` 環境で `av >= 16` に上げない**（`15.1.0` 固定）。また `kotoba-whisper-v2.0-faster` に `word_timestamps=True` を渡さない（alignment head 非搭載でクラッシュ）。
- **チャプター先頭 `t=0.0` をトリミングしない**：末尾の拍手・アウトロのみ `-t` でカットする。
- **`libass` で可変フォント（VF）や生 `.ttc` コレクションを直接使わない**：`TTCollection` でインデックスを展開し静的 `.ttf` をサブセット化して埋め込む。
- **多層グロー装飾の配置に `MarginV` を使わない**：`\an2\pos(960, y)` によるピクセル座標固定を徹底する。
- **`\an7\pos(0,0)` 以外の `\p1`/`\p4` ベクター描画は必ず原点 `(0, 0)`（`min_x == 0 && min_y == 0`）に正規化する**（Rule #10：`libass` の `\an5` 中央揃え計算仕様による右・下ズレ防止）。
- **カタカナ長音符 `ー` を含む当て字サブタイトルを中国語用スタイルに混ぜない**：専用の日本語スタイル（`Title_Reading` / `Title_Sub_JP`）へ分離する。

---

## ライセンス

[MIT](LICENSE)
