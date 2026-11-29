# 防犯カメラ AI 異常検知システム (Surveillance AI Monitor)

本プロジェクトは、定点防犯カメラの録画映像から異常や不審な動きを自動解析・検出する Windows 11 向けデスクトップ GUI アプリケーションです。

**YOLO (Ultralytics / OpenVINO / CUDA)** による高速な一次物体検知と、**LM Studio** で動作するローカル VLM（Vision-Language Model：`google/gemma-4-e4b` 等）による二次文脈解析を組み合わせ、プライバシーを保った完全ローカル環境での長時間録画解析を実現します。

---

## 💡 主な特長 (Features)

- **YOLO × LM Studio (VLM) ハイブリッド非同期解析**
  - **第1段階 (YOLO)**: 動画を時系列順に 1 本ずつ高速デコード（`cap.grab()` 最適化＋即時動的サンプリング）し、対象物体を検知。
  - **静止物体フィルタ (IoU追跡＋局所ROI動き検証)**: 画面内に複数台の駐車車両が映り続ける定点カメラでも、静止車両や信頼度境界での検出チラつきを高精度に除外し、無駄な VLM 送信を抑制します。人物（`person`）は立ち止まり（滞留）を見逃さない保護オプションを標準搭載しています。
  - **第2段階 (LM Studio VLM)**: 検知イベントを非同期ワーカーから各フレームの番号・撮影日時メタデータ付きで LM Studio へ送信。思考モデル（Gemma 4 等）向けに `reasoning_effort="none"` 高速モードを備え、高速かつ安定した異常判定・要約を行います。
- **Windows 11 異種マルチハードウェア動的並列 YOLO & YOLO26 フルラインナップ**
  - PC 構成を実動作チェック付きで自動判定し、**Intel NPU (OpenVINO `npu`)**、**Intel iGPU (OpenVINO `xpu`)**、**NVIDIA dGPU (CUDA FP16 `quantize=16`)**、**CPU (OpenVINO / PyTorch)** からチェックボックスで複数同時選択が可能。
  - 例：`NPU + iGPU + dGPU` の 3 基並列スキャンにより、動画単位の動的ワークスティーリングで時系列を崩さず **単体比約 1.6 倍（推論合計 150 fps 超）** に高速化できます。
  - **YOLO26 全ラインナップ対応**: `yolo26n.pt` / `yolo26s.pt` / `yolo26m.pt` / `yolo26l.pt` / `yolo26x.pt` に全対応。OpenVINO は `batch=1, dynamic=False, quantize=16`（NPU LATENCY モード自動最適化）、CUDA は警告なしの `quantize=16` FP16 推論＋一括 GPU→CPU 転送で高速化。大型モデルで NPU メモリ不足時は `npu → xpu → cpu` へ自動フォールバックします。
  - **省メモリ 50 件 AI 処理待ちキュー & 10 枚バッチ**: VLM キュー投入時に生フレームを即時 JPEG 圧縮保持することで、50 件（最大 500 枚）先行バッファリングしてもメモリ消費を約 200MB 程度に抑え、YOLO 並列スキャンを止めずに処理できます。
  - OpenVINO モデル（既定 FP16）は初回のみ変換して `openvino_cache/` にキャッシュし、2回目以降は即座に再利用します。
- **解析実行中の柔軟なリアルタイム制御 & ゼロ負荷プレビュー**
  - **一時停止 / 再開ボタン (`⏸ 一時停止` / `▶ 再開`)**: YOLO ワーカーと VLM ワーカー双方を安全な区切りで一時停止でき、ETA（残り時間）や最終平均 FPS から停止時間を自動除外します。
  - **実行中ホットリロード & 動的デバイス追加/離脱**: 解析を止めずに、並列推論デバイスのチェック ON/OFF（実行中の動的合流・優雅離脱）や、信頼度閾値・サンプリング間隔・静止物体フィルタ・対象クラス・VLM バッチ枚数・プロンプト等の詳細設定をリアルタイム反映できます。
  - **変更不可項目のロック＆ツールチップ表示**: 実行中に変更できない項目（動画/保存フォルダ・YOLO モデル・imgsz・OpenVINO 量子化・キュー上限等）は自動的にグレーアウトされ、カーソルを合わせると「🔒 実行中のため変更できません」の理由付きツールチップを表示します。
  - **🖼️ 画像プレビュータブ（非選択時完全ゼロ負荷）**: 保存された異常画像・人物画像をフィルタ（「すべて / 異常のみ / 人物のみ」）・スライドショー再生・シークバー・CSV の AI 概要表示付きで閲覧可能。**プレビュータブが選択されている間のみ動作**し、別タブへ切り替えると全タイマー停止＆画像・CSV メモリを即座に解放するため解析速度へ一切影響しません。
- **Windows 11 実用・安定化機能**
  - **ベンチマーク実測付き AI 自動最適設定**: 動画フォルダから複数本を均等サンプリングし、YOLO 実測 FPS・静止物体傾向・LM Studio 実測応答時間に基づいて詳細設定 21 項目を最適化（8GB RAM 機での省メモリ自動抑制にも対応）。結果確認ウィンドウで全項目チェック済みの状態から適用項目を自由に選択可能。
  - **リアルタイム速度メトリクス表示**: プログレスバー直下に YOLO 移動平均 FPS（並列時デバイス別内訳）・フレーム当たり AI 判定時間（秒/枚）・待機キュー数・異常/保存件数をリアルタイム表示。
  - **詳細設定ホバーツールチップ**: 詳細設定タブの全項目と主要コントロールに、マウスカーソルを合わせるだけで意味・上げ下げの影響・目安を表示。
  - 日本語（全角）パス完全対応の画像保存（衝突防止付き）および Excel 対応 UTF-8 BOM 付き構造化 CSV (`detection_log.csv`) 出力。Program Files 等の読み取り専用配置時は `%LOCALAPPDATA%\SurveillanceAIMonitor` へ自動フォールバック。
  - 解析中の Windows 自動スリープ抑止（`SetThreadExecutionState`）、長時間稼働時のログ自動ローテーション＆定期 GC。
  - 設定の自動永続化（`config.json`）、COCO 全 80 クラス＋独自カスタムクラス選択、150% DPI ノート PC 対応の自動ウィンドウサイズ調整、依存ライブラリ環境診断タブを搭載。

---

## 🚀 セットアップと起動 (Windows 11 推奨手順)

### 前提条件
- **Windows 11 (64bit)**
- **LM Studio** がインストール済みで、VLM モデル（例：`google/gemma-4-e4b`）をロードし Local Server（既定 `http://localhost:1234`）が起動していること
- **Python 3.12**（未導入の場合は PowerShell で `winget install -e --id Python.Python.3.12 --scope user`）

### 1. ワンクリック環境構築（推奨）

フォルダ内の **`setup_windows.bat`** をダブルクリックして実行します。

- Windows の 260 文字パス長制限（MAX_PATH）を回避するため、`%LOCALAPPDATA%\SurveillanceAIMonitor\venv` に仮想環境を自動構築します。
- NVIDIA GPU の有無・ドライバ版・GPU 世代（Compute Capability）を自動判定し、**CUDA 13.2 (`cu132`) / CUDA 13.0 (`cu130`) / CUDA 12.8 (`cu128`) / 軽量 CPU 版**から最適な PyTorch を自動導入します。

手動で構築する場合:
```cmd
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 2. GUI アプリケーションの起動

- **`start_monitor.bat`** をダブルクリック（コンソール非表示で GUI が起動します）
- またはコマンドラインから起動:
```cmd
python yolo_ai_monitor_gui.py
```

### 3. CLI（コマンドライン）モードでの実行

バッチ処理やスケジュール実行向けにヘッドレス実行（複数デバイス並列指定対応）にも対応しています:
```cmd
python yolo_ai_monitor_gui.py --cli --video-dir "C:\path\to\videos" --save-dir "C:\path\to\output" --devices ov_npu,ov_gpu,cuda --batch-size 10 --queue-size 50
```

---

## ⚙️ LM Studio 速度優先のおすすめ設定 (Gemma 4 E4B)

LM Studio のモデル読み込み設定で以下を調整すると、複数フレーム解析が大幅に高速化します。

- **GPUオフロード**: 最大（全層 GPU オフロード）
- **Max Concurrent Predictions**: `1`（Unified KV Cache は `OFF`）
- **Context Checkpoints**: `0`（または `1`）
- **コンテキスト長**: `8192`（VRAM 8GB 機で溢れる場合は `4096`〜`6144`）
- **Flash Attention / KVキャッシュをGPUにオフロード**: `ON`
- **アイドル時自動アンロード (TTL)**: `OFF`
- 本アプリ「⚙️ 詳細設定」の **「⚡ 高速モード（AIの思考プロセスを抑制）」** は既定 `ON` のまま使用してください。

---

## 📦 Windows 用 EXE 配布版（オンデマンド自動ダウンロード対応・超軽量）

Python 環境が入っていない他の Windows 11 PC でも、**GitHub Releases** から `SurveillanceAIMonitor-v2.0.1-win64.zip`（**約 11 MB**）をダウンロード＆展開し、中の **`SurveillanceAIMonitor.exe`** をダブルクリックするだけで起動できます。

- **初回起動ウィザード**: Python 3.12 と基本ランタイム（約 350 MB）を `%LOCALAPPDATA%\SurveillanceAIMonitor\venv` へ自動構築します。
- **オンデマンド導入（CUDA 13 / 12.8 自動判定）**: **OpenVINO（Intel NPU / iGPU / CPU 高速化・約 250 MB）** や **NVIDIA CUDA（ドライバ 595+＆Turing 以降なら CUDA 13.2、580+ なら CUDA 13.0、旧ドライバ／GTX 10 系なら CUDA 12.8 を自動選択・約 2.8 GB）** を、初回ウィザードまたはアプリ画面の「並列推論デバイス」ボタン／「ℹ️ 環境・情報」タブから**使うときだけ自動ダウンロード**できます。

自分でビルドする場合は **`build_exe.bat`** を実行してください（約 15 秒で軽量ランチャー EXE と Release 用 ZIP を自動生成します。オフライン全同梱版が必要な場合は `build_exe.bat --full`）。

---

## 📁 プロジェクト構成

```text
├── launcher.py                  # 超軽量ランチャー EXE (初回自動構築・オンデマンドDL)
├── yolo_ai_monitor_gui.py       # メインエントリポイント (GUI / CLI 両対応)
├── yolo_ai_monitor_gui_beta.py  # 互換ランチャー（メイン版へ統合済み）
├── setup_windows.bat            # Windows 向け自動セットアップ
├── start_monitor.bat            # GUI ワンクリック起動
├── build_exe.bat                # 超軽量ランチャー EXE & Release ZIP ビルド
├── requirements.txt             # 依存ライブラリ一覧
├── surveillance_monitor/        # コアモジュール群
│   ├── constants.py             # COCO全80クラス・YOLO26ラインナップ・既定プロンプト等
│   ├── config.py                # 設定データモデル・config.json 永続化・検証
│   ├── runtime_manager.py       # オンデマンド環境管理 (uv / Python / OpenVINO / CUDA 12.8)
│   ├── system_utils.py          # マルチHW検出・日本語パス保存・スリープ抑止
│   ├── video_utils.py           # 動画走査・撮影日時復元・高速デコード
│   ├── detector.py              # YOLO推論・OpenVINOキャッシュ・静止物体追跡
│   ├── vlm_client.py            # LM Studio API連携・応答パーサー
│   ├── auto_tuner.py            # 実動画ベンチマーク付き AI 詳細自動最適化
│   ├── tooltips.py              # ホバーツールチップ（動的ロック通知対応）・設定解説辞書
│   ├── preview_tab.py           # 保存画像プレビュー再生タブ（非選択時完全ゼロ負荷）
│   ├── pipeline.py              # 動的マルチHW並列・一時停止/再開・実行中設定反映パイプライン
│   └── gui.py                   # CustomTkinter 4タブGUI・自動設定選択モーダル
└── tests/
    └── test_core.py             # コア機能自動単体テスト (pytest)
```

---

## ⚠️ 免責事項・サポート方針 (Disclaimer & Support)

- **無保証・自己責任**  
  本プログラムは個人の趣味および技術検証目的で制作されたものであり、動作の保証やサポート・問合せ対応等は一切行いません。ご利用はすべて自己責任でお願いいたします。

## 📄 ライセンス (License)

本プロジェクトのソースコードは [AGPL-3.0 License](LICENSE) のもとで公開されています（無保証・AGPL-3.0 条件での複製・改変・再配布可）。  
同梱ランタイムおよび外部ライブラリの著作権・ライセンス一覧は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。

- **YOLO (Ultralytics):** 本プログラムは Ultralytics YOLO を使用しており、AGPL-3.0 に基づいて利用・配布されます。
- **LM Studio:** 本ツールはローカルで動作する LM Studio の OpenAI 互換 API と通信して動作します。LM Studio 本体の利用に関しては、LM Studio の利用規約に従ってください。
