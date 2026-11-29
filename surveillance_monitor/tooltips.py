"""CustomTkinter 用ホバーツールチップ（動的ロック表示対応）および全設定項目の詳細解説テキスト。"""

from __future__ import annotations

import tkinter as tk
from typing import Iterable, List, Optional


class HoverTooltip:
    """
    マウスホバー時に画面端のはみ出しを自動補正して詳細説明を表示するダーク対応ツールチップ。
    実行中ロック時は set_lock_notice() により上部にロック理由を強調表示できる。
    """

    def __init__(
        self,
        widget: tk.Misc,
        text: str,
        delay_ms: int = 320,
        wrap_length: int = 390,
    ) -> None:
        self.widget = widget
        self.text = text
        self.lock_notice: Optional[str] = None
        self.delay_ms = delay_ms
        self.wrap_length = wrap_length
        self._after_id: Optional[str] = None
        self._leave_id: Optional[str] = None
        self._tip_win: Optional[tk.Toplevel] = None

        # CustomTkinter 複合ウィジェット（CTkEntry / CTkComboBox 等）では disabled 時の
        # 枠・矢印 (_canvas) や内部ラベル (_text_label) にも確実にホバーを紐付ける
        bind_targets: List[tk.Misc] = [self.widget]
        for attr in ("_canvas", "_entry", "_text_label", "_image_label"):
            sub = getattr(self.widget, attr, None)
            if isinstance(sub, tk.Misc) and sub not in bind_targets:
                bind_targets.append(sub)

        for target in bind_targets:
            try:
                target.bind("<Enter>", self._on_enter, add="+")
                target.bind("<Leave>", self._on_leave, add="+")
                target.bind("<ButtonPress>", self._on_press, add="+")
            except Exception:
                pass
        try:
            self.widget.bind("<Destroy>", self._on_destroy, add="+")
        except Exception:
            pass

    def set_lock_notice(self, notice: Optional[str]) -> None:
        """実行中ロック等の動的メッセージをセット（None で解除）。"""
        self.lock_notice = notice
        if self._tip_win is not None:
            self._hide()

    def get_display_text(self) -> str:
        if self.lock_notice:
            return f"🔒 {self.lock_notice}\n\n{self.text}"
        return self.text

    def _on_enter(self, _event=None) -> None:
        self._cancel_leave()
        if self._tip_win is not None:
            return
        self._cancel_timer()
        try:
            self._after_id = self.widget.after(self.delay_ms, self._show)
        except Exception:
            pass

    def _on_leave(self, _event=None) -> None:
        self._cancel_timer()
        self._cancel_leave()
        # 複合ウィジェット内部 (_canvas <-> _entry) の瞬間的な移動によるチラつきを防止
        try:
            self._leave_id = self.widget.after(35, self._hide)
        except Exception:
            self._hide()

    def _on_press(self, _event=None) -> None:
        self._cancel_timer()
        self._cancel_leave()
        self._hide()

    def _on_destroy(self, _event=None) -> None:
        self._cancel_timer()
        self._cancel_leave()
        self._hide()

    def _cancel_timer(self) -> None:
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _cancel_leave(self) -> None:
        if self._leave_id is not None:
            try:
                self.widget.after_cancel(self._leave_id)
            except Exception:
                pass
            self._leave_id = None

    def _show(self) -> None:
        self._after_id = None
        if self._tip_win is not None:
            return
        try:
            if not self.widget.winfo_exists():
                return
            x = self.widget.winfo_pointerx() + 14
            y = self.widget.winfo_pointery() + 18

            win = tk.Toplevel(self.widget)
            win.wm_overrideredirect(True)
            win.attributes("-topmost", True)
            border_color = "#F59E0B" if self.lock_notice else "#334155"
            win.configure(bg=border_color)

            inner = tk.Frame(win, bg="#0F172A", padx=10, pady=7)
            inner.pack(padx=1, pady=1)

            if self.lock_notice:
                lbl_lock = tk.Label(
                    inner,
                    text=f"🔒 {self.lock_notice}",
                    justify="left",
                    bg="#0F172A",
                    fg="#FBBF24",
                    font=("Yu Gothic UI", 9, "bold"),
                    wraplength=self.wrap_length,
                )
                lbl_lock.pack(anchor="w", pady=(0, 4))

            lbl = tk.Label(
                inner,
                text=self.text,
                justify="left",
                bg="#0F172A",
                fg="#F1F5F9",
                font=("Yu Gothic UI", 9),
                wraplength=self.wrap_length,
            )
            lbl.pack(anchor="w")

            win.update_idletasks()
            tw = win.winfo_reqwidth()
            th = win.winfo_reqheight()
            sw = win.winfo_screenwidth()
            sh = win.winfo_screenheight()

            if x + tw > sw - 12:
                x = max(12, self.widget.winfo_pointerx() - tw - 14)
            if y + th > sh - 40:
                y = max(12, self.widget.winfo_pointery() - th - 14)

            win.wm_geometry(f"+{x}+{y}")
            self._tip_win = win
        except Exception:
            self._hide()

    def _hide(self) -> None:
        if self._tip_win is not None:
            try:
                self._tip_win.destroy()
            except Exception:
                pass
            self._tip_win = None


def attach_tooltip(
    widgets: tk.Misc | Iterable[tk.Misc], text: str
) -> List[HoverTooltip]:
    """1つまたは複数のウィジェットへツールチップを紐付け、インスタンス一覧を返す。"""
    tips: List[HoverTooltip] = []
    if isinstance(widgets, tk.Misc):
        tips.append(HoverTooltip(widgets, text))
    else:
        for w in widgets:
            if w is not None:
                tips.append(HoverTooltip(w, text))
    return tips


LOCK_NOTICE_RUNNING = "実行中のため変更できません（解析を停止してから変更してください）"


# 全設定項目の詳細ツールチップ解説辞書
SETTING_TOOLTIPS = {
    # メイン解析タブ
    "video_dir": (
        "【動画フォルダ】\n"
        "防犯カメラの録画ファイル（.mp4 / .avi / .mkv / .mov 等）が入ったフォルダです。\n"
        "サブフォルダ（例: 20261124/08/15.mp4）も自動で再帰走査し、時系列順に並び替えます。"
    ),
    "save_dir": (
        "【保存フォルダ】\n"
        "異常判定されたフレーム画像（JPEG）と解析ログ（detection_log.csv）の保存先です。\n"
        "日本語を含むフォルダパスにも対応しています。"
    ),
    "device_label": (
        "【推論デバイス (YOLO 一次検知・並列実行対応)】\n"
        "YOLO の物体検知を実行するハードウェアを選択します（複数チェックで同時並列スキャン可能）。\n"
        "・Intel NPU + Intel iGPU: VRAM を消費せず高速に並列処理できます。\n"
        "・+ NVIDIA dGPU (CUDA FP16): VRAM に余裕があれば 3 基並列でさらに高速化します。\n"
        "・CPU: 動画デコードと CPU を取り合うため、専用アクセラレータが無い PC 向けです。"
    ),
    "selected_device_keys": (
        "【YOLO 並列推論デバイス選択（実行中も動的変更可能）】\n"
        "チェックを入れたすべてのハードウェアで別々の動画を同時に並列スキャンします。\n"
        "・解析実行中でもチェックの ON/OFF でデバイスを動的に追加・離脱できます。\n"
        "・NPU + iGPU (+ dGPU) のような専用アクセラレータ並列が最速です。"
    ),
    "yolo_model": (
        "【YOLO モデル (YOLO26 フルラインナップ対応)】\n"
        "一次検知に使用するモデルを選択します（YOLO26 は NMS-Free 設計で高速・高精度）。\n"
        "・「自動」: フォルダに best.pt があれば優先、無ければ yolo26s.pt を使用。\n"
        "・yolo26n.pt (Nano): 超軽量・最速（長時間録画や低スペック PC 向け）\n"
        "・yolo26s.pt (Small): 速度と精度の最適バランス（標準推奨）\n"
        "・yolo26m.pt (Medium): 中型高精度（NPU / iGPU / dGPU 推奨）\n"
        "・yolo26l.pt / yolo26x.pt (Large / Extra Large): 遠方・暗所の最高精度（iGPU / CUDA 推奨）\n"
        "・右の「...」ボタンで独自学習した .pt ファイルも指定可能です。"
    ),
    "auto_config": (
        "【AI 自動最適設定（ベンチマーク実測付き）】\n"
        "動画フォルダから複数本の動画を自動サンプリングし、\n"
        "① YOLO の実測フレームレート\n"
        "② 駐車車両など静止物体の映り込み傾向\n"
        "③ LM Studio (VLM) の実測判定速度\n"
        "を計測して詳細設定を含めた最適値を提案します。\n"
        "算出後は確認ウィンドウが開き、適用したい項目だけ選んで反映できます。"
    ),
    "target_classes": (
        "【検出対象クラス（実行中も変更可能）】\n"
        "YOLO が反応する物体種別を指定します（COCO 全80クラス＋独自カスタム名）。\n"
        "不要なクラスを外すことで誤検知と処理時間を減らせます。\n"
        "すべてチェックを外すと「全クラス対象（フィルタなし）」になります。"
    ),
    "debug_mode": (
        "【デバッグログ保存（実行中も変更可能）】\n"
        "ON にすると詳細な動作ログ（静止スキップ履歴やエラー詳細）を\n"
        "surveillance_ai_debug.log ファイルへ追記保存します。\n"
        "OFF の間はログファイルを作成しません。"
    ),
    # 詳細設定 A: LM Studio (VLM)
    "lm_url": (
        "【LM Studio Endpoint URL（実行中も変更可能）】\n"
        "LM Studio の Local Server の接続先 URL です。\n"
        "通常は http://localhost:1234/v1/chat/completions です。\n"
        "http://localhost:1234 のように短縮入力しても自動補完されます。"
    ),
    "lm_model": (
        "【VLM モデル名（実行中も変更可能）】\n"
        "LM Studio にロードされている画像対応モデル (VLM) の API 識別子です。\n"
        "「モデル自動取得」を押すと、埋め込み専用モデルを自動除外してロード中の VLM を一覧取得します。"
    ),
    "vlm_batch_size": (
        "【1回最大バッチ枚数 (推奨: 8〜12 / 既定: 10・実行中も変更可能)】\n"
        "1回の AI 問い合わせにまとめて送るフレームの上限枚数です。\n"
        "・増やす (10〜12): 時系列の前後文脈を広く見られ、リクエスト回数が減ります。\n"
        "・減らす (4〜6): 1回の応答が速く省メモリ（低 VRAM・低コンテキスト環境向け）になります。"
    ),
    "vlm_queue_max_size": (
        "【AI 処理待ちキュー上限 件 (推奨: 50 / 範囲: 4〜200)】\n"
        "YOLO が検知したイベントバッチを、LM Studio の処理完了を待たずに先行バッファリングできる最大件数です。\n"
        "・フレームは即時 JPEG 圧縮して保持するため、50 件溜めてもメモリ消費は約 200MB 程度と軽量です。\n"
        "・マルチデバイス並列 YOLO の高速スキャンを止めずに先行処理させたい場合は 50 以上が推奨です。"
    ),
    "max_img_size": (
        "【画像リサイズ最大長 px (推奨: 640〜800・実行中も変更可能)】\n"
        "LM Studio へ送る前に画像長辺をこのサイズ以下へ縮小します（保存画像は元解像度のままです）。\n"
        "・小さくする (640): トークン消費が減り AI 判定が高速化します。\n"
        "・大きくする (800〜1024): 遠方の人物や細部の視認性が向上しますが処理時間が増えます。"
    ),
    "max_tokens": (
        "【Max Tokens (推奨: 思考抑制ON時は 512〜1024・実行中も変更可能)】\n"
        "AI 応答の最大生成トークン数です。\n"
        "少なすぎると回答が途中で切れ、多すぎると暴走時の待ち時間が長くなります。"
    ),
    "vlm_timeout_sec": (
        "【API タイムアウト 秒 (推奨: 120〜240・実行中も変更可能)】\n"
        "LM Studio からの応答を待つ最大秒数です。\n"
        "重い VLM や大きなバッチ枚数を使う場合は長めに設定してください。"
    ),
    "disable_thinking": (
        "【高速モード: 思考プロセス抑制 (推奨: ON・実行中も変更可能)】\n"
        "Gemma 4 などの思考対応モデルへ reasoning_effort='none' を送り、\n"
        "長い思考文を省いて「判定・フレーム・概要」だけを高速出力させます。\n"
        "非対応モデルでエラーが出た場合は自動で通常送信へフォールバックするため安全です。"
    ),
    # 詳細設定 B: 静止物体フィルタ・誤検知抑制・保存
    "ignore_static_objects": (
        "【静止物体フィルタ (推奨: ON・実行中も変更可能)】\n"
        "画面内に停まり続けている駐車車両などを複数物体トラッキング＋局所ピクセル動き検証で自動除外します。\n"
        "ON にすると「動いていない車だけの無駄な AI 送信」を大幅に削減し、1日分の解析を数倍高速化します。"
    ),
    "protect_static_person": (
        "【人物の滞留保護 (推奨: ON・実行中も変更可能)】\n"
        "静止物体フィルタが ON のときでも、人物 (person) だけは動かずに立ち止まっていても除外せず検知します。\n"
        "不審者が敷地内でじっと様子をうかがう（滞留）ケースの見逃しを防ぎます。"
    ),
    "min_move_dist_px": (
        "【最小移動量閾値 px (推奨: 1080p で 15.0 前後・実行中も変更可能)】\n"
        "物体が「動いた」とみなすバウンディングボックス中心の移動ピクセル数です。\n"
        "・小さくする: わずかな動きにも敏感に反応（誤検知はやや増える）。\n"
        "・大きくする: 揺れや検出ブレに強くなる（ゆっくりした動きには鈍くなる）。"
    ),
    "use_adaptive_threshold": (
        "【アダプティブ閾値制御 (既定: OFF・実行中も変更可能)】\n"
        "AI が「異常なし」と連続判定したときに YOLO 信頼度閾値を上限付きで緩やかに引き上げ、\n"
        "「異常あり」または未検知動画が続くと自動で元の閾値へ戻します。\n"
        "静止フィルタで十分抑えられる環境では OFF（一定感度）が安定します。"
    ),
    "save_person_on_normal": (
        "【異常なし時の人物補完保存 (既定: OFF・実行中も変更可能)】\n"
        "ON にすると、AI が「異常なし」と判定した場合でも人物が映ったフレームを PERSON_ として保存・CSV 記録します。\n"
        "「不審でなくても敷地へ来た人は全員記録したい」場合に便利です。"
    ),
    # 詳細設定 C: YOLO 検出・OpenVINO
    "base_yolo_conf": (
        "【初期信頼度閾値 Base Conf (推奨: 0.40〜0.55・実行中も変更可能)】\n"
        "YOLO が物体を検出採用する最低スコアです（0.05〜0.95）。\n"
        "・下げる (0.35〜0.45): 夜間・遠方・傘やフードの人物を拾いやすくなる（誤検知は増える）。\n"
        "・上げる (0.55〜0.65): 誤検知が減り高速になる（不鮮明な対象は見逃しやすくなる）。"
    ),
    "min_area_ratio": (
        "【最小検出面積比 (推奨: 0.003〜0.01・実行中も変更可能)】\n"
        "画面全体の面積に対して、検出枠がこの比率未満の極小物体を無視します。\n"
        "例: 0.005 = 画面の 0.5% 以上の大きさのみ採用。遠くの公道の小さな車を除外したい時は 0.01 へ上げます。"
    ),
    "yolo_imgsz": (
        "【推論入力サイズ imgsz (推奨: 640)】\n"
        "YOLO へ入力する画像解像度です（320〜1280、32の倍数推奨）。\n"
        "・640: 標準で高速・バランス良好。\n"
        "・960 / 1280: 遠くの小さな人物の検出精度が上がりますが推論は重くなります。\n"
        "※OpenVINO キャッシュはサイズ別に自動管理されます。"
    ),
    "openvino_precision": (
        "【OpenVINO 量子化モード (推奨: FP16)】\n"
        "Intel NPU / iGPU / CPU 用のモデル変換形式です（初回のみ変換しキャッシュ再利用します）。\n"
        "・FP16 (quantize=16): 高速・高精度・追加ライブラリ不要で最も安定（推奨）。\n"
        "・FP32: 変換による誤差が最小ですがやや重め。\n"
        "・INT8 (quantize=8): 最軽量ですが別途 nncf パッケージが必要でカスタムモデルでは精度低下に注意。"
    ),
    # 詳細設定 D: サンプリング & イベント区切り
    "normal_interval_sec": (
        "【通常時サンプリング 秒 (推奨: 0.5〜1.0・実行中も変更可能)】\n"
        "何も検知していない通常時に何秒おきに YOLO 検査するか指定します。\n"
        "・0.5秒: 素早い通過も取りこぼしにくい標準値。\n"
        "・1.0〜2.0秒: 1日分の処理時間を大幅に短縮したい場合（早足通過の見逃しに注意）。"
    ),
    "high_interval_sec": (
        "【検知時サンプリング 秒 (推奨: 0.1〜0.25 / 0で全フレーム・実行中も変更可能)】\n"
        "物体を検知した直後に切り替わる高頻度スキャン間隔です。\n"
        "通常時より細かく追跡し、人物の動きや侵入の瞬間を逃さず捉えます。"
    ),
    "tracking_duration_sec": (
        "【検知時追跡時間 秒 (推奨: 5.0・実行中も変更可能)】\n"
        "最後の物体検知から何秒間、高頻度サンプリングを維持するかを指定します。\n"
        "一時的に影や柱に隠れても追跡状態を継続できます。"
    ),
    "min_collect_interval_sec": (
        "【VLM 最小収集間隔 秒 (推奨: 1.0〜1.5・実行中も変更可能)】\n"
        "検知フレームを AI (LM Studio) 用バッファへ採用する最小時間間隔です。\n"
        "短すぎるとほぼ同じ絵を大量送信して遅くなり、長すぎると動きの途中経過が抜けます。"
    ),
    "event_gap_flush_sec": (
        "【別イベント区切り時間差 秒 (推奨: 20〜60・実行中も変更可能)】\n"
        "前の検知フレームからこの秒数以上間隔が空いた場合、別の出来事として先に AI 解析へ送信します。\n"
        "異なる時間帯の無関係な映像が同じバッチに混ざるのを防ぎます。"
    ),
}
