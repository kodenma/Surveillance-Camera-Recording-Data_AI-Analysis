"""CustomTkinter ベースの統合デスクトップ GUI（Windows 11 マルチPC・一時停止・実行中動的変更・プレビュー対応）。"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import os
from pathlib import Path
import sys
import threading
import time
from tkinter import filedialog, messagebox
from typing import Any, Callable, Dict, List, Optional
import customtkinter as ctk
import psutil

from .auto_tuner import (
    AutoTuneItem,
    AutoTuneReport,
    run_benchmark_and_auto_tune,
)
from .config import AppConfig, load_config, save_config
from .constants import (
    ALL_COCO_CLASSES,
    APP_TITLE,
    APP_VERSION,
    COCO_CLASSES_BY_CATEGORY,
    DEFAULT_AI_PROMPT,
    DEFAULT_YOLO_MODELS,
    GITHUB_URL,
    OPENVINO_PRECISION_OPTIONS,
)
from .pipeline import AnalysisPipeline, PipelineStats, ProgressSnapshot
from .preview_tab import ImagePreviewTab
from .runtime_manager import (
    BackendStatus,
    execute_backend_action,
    get_backend_status,
    launch_deferred_backend_updater,
)
from .system_utils import (
    HardwareDevice,
    check_required_packages,
    detect_hardware_devices,
    ensure_stdio_for_windowed_exe,
    get_app_base_dir,
    get_nvidia_vram_usage,
    get_writable_data_dir,
    open_folder_in_explorer,
)
from .tooltips import (
    LOCK_NOTICE_RUNNING,
    SETTING_TOOLTIPS,
    HoverTooltip,
    attach_tooltip,
)
from .vlm_client import (
    fetch_lm_models,
    test_lm_connection,
)

UI_FONT = "Yu Gothic UI"
MONO_FONT = "Consolas"
MAX_GUI_LOG_LINES = 2000

_DEVICE_KEY_SHORT = {
    "ov_npu": "NPU",
    "ov_gpu": "iGPU",
    "cuda": "CUDA",
    "ov_cpu": "OV-CPU",
    "torch_cpu": "CPU",
}


def _format_setting_value(value: Any) -> str:
    """設定値を結果画面・ログ用にわかりやすく整形する。"""
    if isinstance(value, list):
        return " + ".join(_DEVICE_KEY_SHORT.get(str(v), str(v)) for v in value)
    if isinstance(value, bool):
        return "ON" if value else "OFF"
    if isinstance(value, float):
        if abs(value) < 0.1:
            return f"{value:.4f}".rstrip("0").rstrip(".") or "0"
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return str(value)


class ClassSelectionWindow(ctk.CTkToplevel):
    """COCO 全80クラス＋独自カスタムクラスを選択するモーダルダイアログ。"""

    def __init__(self, parent, selected_classes_list: List[str], on_apply_callback) -> None:
        super().__init__(parent)
        self.title("検出対象クラス 一覧設定 (COCO 全80クラス + カスタム)")
        self.geometry("760x640")
        self.minsize(640, 500)
        self.transient(parent)
        self.grab_set()

        self.selected_set = {c.strip().lower() for c in selected_classes_list if c.strip()}
        self.on_apply_callback = on_apply_callback
        self.checkboxes: Dict[str, ctk.BooleanVar] = {}

        coco_lower = {c.lower() for c in ALL_COCO_CLASSES}
        self.custom_initial = [
            c.strip()
            for c in selected_classes_list
            if c.strip() and c.strip().lower() not in coco_lower
        ]

        self._create_widgets()

    def _create_widgets(self) -> None:
        main_frame = ctk.CTkFrame(self)
        main_frame.pack(fill="both", expand=True, padx=14, pady=14)

        top_bar = ctk.CTkFrame(main_frame, fg_color="transparent")
        top_bar.pack(fill="x", pady=(0, 6))

        ctk.CTkButton(
            top_bar, text="すべて選択", width=105, fg_color="gray", command=self._select_all
        ).pack(side="left", padx=4)
        ctk.CTkButton(
            top_bar, text="すべて解除", width=105, fg_color="gray", command=self._deselect_all
        ).pack(side="left", padx=4)
        ctk.CTkButton(
            top_bar,
            text="防犯基本セット",
            width=125,
            fg_color="#0284C7",
            command=self._select_security_preset,
        ).pack(side="left", padx=4)
        ctk.CTkLabel(
            top_bar,
            text="※すべて解除すると「全クラス対象」になります",
            text_color="gray",
            font=(UI_FONT, 11),
        ).pack(side="right", padx=6)

        scroll_frame = ctk.CTkScrollableFrame(main_frame)
        scroll_frame.pack(fill="both", expand=True, pady=6)

        for category, cls_list in COCO_CLASSES_BY_CATEGORY.items():
            ctk.CTkLabel(
                scroll_frame,
                text=f"■ {category} ({len(cls_list)})",
                font=(UI_FONT, 12, "bold"),
            ).pack(anchor="w", pady=(10, 2), padx=4)

            grid_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")
            grid_frame.pack(fill="x", padx=10, pady=2)

            for i, cls_name in enumerate(cls_list):
                var = ctk.BooleanVar(value=(cls_name.lower() in self.selected_set))
                chk = ctk.CTkCheckBox(
                    grid_frame, text=cls_name, variable=var, font=(UI_FONT, 11)
                )
                chk.grid(row=i // 4, column=i % 4, sticky="w", padx=8, pady=3)
                self.checkboxes[cls_name] = var

        custom_frame = ctk.CTkFrame(main_frame)
        custom_frame.pack(fill="x", pady=8, padx=2)
        ctk.CTkLabel(
            custom_frame,
            text="✍️ カスタムクラス追加（独自モデル用・カンマ区切り）:",
            font=(UI_FONT, 11, "bold"),
        ).pack(anchor="w", padx=8, pady=(6, 2))
        self.entry_custom = ctk.CTkEntry(
            custom_frame,
            placeholder_text="例: intruder, helmet, package",
        )
        self.entry_custom.pack(fill="x", padx=8, pady=(0, 8))
        if self.custom_initial:
            self.entry_custom.insert(0, ", ".join(self.custom_initial))

        ctk.CTkButton(
            main_frame,
            text="設定を適用して閉じる",
            fg_color="#16A34A",
            hover_color="#15803D",
            height=36,
            font=(UI_FONT, 12, "bold"),
            command=self._apply_and_close,
        ).pack(fill="x", pady=(4, 0))

    def _select_all(self) -> None:
        for var in self.checkboxes.values():
            var.set(True)

    def _deselect_all(self) -> None:
        for var in self.checkboxes.values():
            var.set(False)

    def _select_security_preset(self) -> None:
        preset = {"person", "car", "motorcycle", "bicycle", "truck", "dog", "cat"}
        for name, var in self.checkboxes.items():
            var.set(name in preset)

    def _apply_and_close(self) -> None:
        res = [cls for cls, var in self.checkboxes.items() if var.get()]
        custom_text = self.entry_custom.get().strip()
        if custom_text:
            for item in custom_text.split(","):
                cleaned = item.strip()
                if cleaned and cleaned not in res:
                    res.append(cleaned)
        self.on_apply_callback(res)
        self.destroy()


class AutoTuneResultWindow(ctk.CTkToplevel):
    """
    AI 自動最適設定（ベンチマーク実測結果）の確認および適用項目選択モーダル。
    既定で全項目にチェックが入っており、外した項目は適用されない。
    """

    def __init__(
        self,
        parent,
        report: AutoTuneReport,
        on_apply_callback: Callable[[Dict[str, Any], List[AutoTuneItem]], None],
    ) -> None:
        super().__init__(parent)
        self.title("🤖 AI自動最適設定 — ベンチマーク結果と適用項目の選択")
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        w = min(980, max(800, sw - 90))
        h = min(740, max(560, sh - 100))
        x = max(20, (sw - w) // 2)
        y = max(16, (sh - h) // 2)
        self.geometry(f"{w}x{h}+{x}+{y}")
        self.minsize(780, 520)
        self.transient(parent)
        self.grab_set()

        self.report = report
        self.on_apply_callback = on_apply_callback
        self.item_vars: Dict[str, ctk.BooleanVar] = {}
        self.items_by_key: Dict[str, AutoTuneItem] = {it.key: it for it in report.items}

        self._create_widgets()
        self._update_apply_button_label()

    def _create_widgets(self) -> None:
        root = ctk.CTkFrame(self)
        root.pack(fill="both", expand=True, padx=14, pady=12)

        b = self.report.benchmark
        summary_box = ctk.CTkFrame(root, fg_color="#1E293B")
        summary_box.pack(fill="x", pady=(0, 8))

        ctk.CTkLabel(
            summary_box,
            text=f"📊 実測ベンチマーク結果  ({b.source_desc} / 所要 {b.elapsed_sec:.1f}秒)",
            font=(UI_FONT, 13, "bold"),
            text_color="#38BDF8",
        ).pack(anchor="w", padx=12, pady=(8, 4))

        yolo_str = (
            f"{b.yolo_bench_fps:.1f} fps ({b.yolo_bench_ms:.1f} ms/枚, {b.yolo_bench_frames}枚実測)"
            if b.yolo_bench_fps
            else "未計測"
        )
        vram_str = f"{b.vram_used_mb}/{b.vram_total_mb} MB" if b.vram_total_mb else "N/A"
        video_str = (
            f"計 {b.total_videos}本 (均等サンプル {b.sampled_videos}本) / "
            f"{b.video_width}x{b.video_height} @ {b.video_fps:.1f}fps (平均 {b.avg_video_duration_sec:.0f}秒)"
            if b.total_videos > 0
            else "動画未指定 (1920x1080 基準)"
        )
        line1 = f"・PC/動画 : CPU {b.cpu_cores}コア / RAM {b.ram_total_gb:.1f}GB / VRAM {vram_str}  |  {video_str}"
        line2 = (
            f"・YOLO実測: [{b.yolo_bench_device}] {yolo_str}  |  "
            f"静止物体映り込み率: {b.static_object_ratio * 100:.0f}%"
        )
        est_scan_str = ""
        norm_item = self.items_by_key.get("normal_interval_sec")
        if b.total_videos > 0 and b.yolo_bench_fps and b.yolo_bench_fps > 0 and norm_item:
            rec_int = max(0.1, float(norm_item.recommended_value))
            est_frames = (b.total_videos * b.avg_video_duration_sec) / rec_int
            est_min = (est_frames / b.yolo_bench_fps) * 1.4 / 60.0
            est_scan_str = f"  |  全{b.total_videos}本YOLO走査目安(単体): 約 {est_min:.0f} 分"
        line3 = f"・VLM実測 : {b.vlm_bench_note}{est_scan_str}"

        ctk.CTkLabel(
            summary_box,
            text=f"{line1}\n{line2}\n{line3}",
            justify="left",
            anchor="w",
            font=(MONO_FONT, 11),
            text_color="#E2E8F0",
        ).pack(fill="x", padx=14, pady=(0, 8))

        toolbar = ctk.CTkFrame(root, fg_color="transparent")
        toolbar.pack(fill="x", pady=(0, 6))

        ctk.CTkButton(
            toolbar, text="すべて選択", width=100, fg_color="#475569", command=self._select_all
        ).pack(side="left", padx=(0, 6))
        ctk.CTkButton(
            toolbar,
            text="変更ありのみ選択",
            width=136,
            fg_color="#0284C7",
            command=self._select_changed_only,
        ).pack(side="left", padx=(0, 6))
        ctk.CTkButton(
            toolbar, text="すべて解除", width=100, fg_color="#475569", command=self._deselect_all
        ).pack(side="left", padx=(0, 8))

        changed_cnt = sum(1 for it in self.report.items if it.changed)
        ctk.CTkLabel(
            toolbar,
            text=(
                f"全 {len(self.report.items)} 項目中 {changed_cnt} 項目に変更提案あり "
                "（チェックを外した項目は現在の設定を維持します）"
            ),
            text_color="#CBD5E1",
            font=(UI_FONT, 11),
        ).pack(side="right", padx=4)

        scroll = ctk.CTkScrollableFrame(root)
        scroll.pack(fill="both", expand=True, pady=(0, 10))

        hdr = ctk.CTkFrame(scroll, fg_color="#334155")
        hdr.pack(fill="x", padx=2, pady=(0, 4))
        hdr.grid_columnconfigure(0, weight=0, minsize=220)
        hdr.grid_columnconfigure(1, weight=0, minsize=250)
        hdr.grid_columnconfigure(2, weight=1)
        ctk.CTkLabel(hdr, text="適用 / 設定項目", font=(UI_FONT, 11, "bold"), anchor="w").grid(
            row=0, column=0, sticky="w", padx=10, pady=5
        )
        ctk.CTkLabel(hdr, text="現在値  →  推奨値", font=(UI_FONT, 11, "bold"), anchor="w").grid(
            row=0, column=1, sticky="w", padx=8, pady=5
        )
        ctk.CTkLabel(hdr, text="推奨理由（実測根拠）", font=(UI_FONT, 11, "bold"), anchor="w").grid(
            row=0, column=2, sticky="w", padx=8, pady=5
        )

        last_category = ""
        for item in self.report.items:
            if item.category != last_category:
                last_category = item.category
                ctk.CTkLabel(
                    scroll,
                    text=f"■ {item.category}",
                    font=(UI_FONT, 12, "bold"),
                    text_color="#93C5FD",
                    anchor="w",
                ).pack(fill="x", padx=6, pady=(8, 2))

            row_bg = "#1E293B" if item.changed else "#111827"
            row_frame = ctk.CTkFrame(scroll, fg_color=row_bg)
            row_frame.pack(fill="x", padx=2, pady=2)
            row_frame.grid_columnconfigure(0, weight=0, minsize=220)
            row_frame.grid_columnconfigure(1, weight=0, minsize=250)
            row_frame.grid_columnconfigure(2, weight=1)

            var = ctk.BooleanVar(value=bool(item.selected))
            self.item_vars[item.key] = var
            chk = ctk.CTkCheckBox(
                row_frame,
                text=item.label,
                variable=var,
                font=(UI_FONT, 11, "bold" if item.changed else "normal"),
                command=self._update_apply_button_label,
            )
            chk.grid(row=0, column=0, sticky="w", padx=8, pady=6)

            cur_s = _format_setting_value(item.current_value)
            rec_s = _format_setting_value(item.recommended_value)
            if item.changed:
                val_text = f"[変更] {cur_s}  →  {rec_s}"
                val_color = "#4ADE80"
            else:
                val_text = f"[維持] {rec_s}"
                val_color = "#94A3B8"

            lbl_val = ctk.CTkLabel(
                row_frame,
                text=val_text,
                text_color=val_color,
                anchor="w",
                font=(MONO_FONT, 11, "bold" if item.changed else "normal"),
                wraplength=240,
                justify="left",
            )
            lbl_val.grid(row=0, column=1, sticky="w", padx=6, pady=6)

            lbl_reason = ctk.CTkLabel(
                row_frame,
                text=item.reason,
                text_color="#E2E8F0" if item.changed else "#94A3B8",
                anchor="w",
                justify="left",
                font=(UI_FONT, 10),
                wraplength=420,
            )
            lbl_reason.grid(row=0, column=2, sticky="ew", padx=8, pady=6)

            tip = SETTING_TOOLTIPS.get(item.key)
            if tip:
                attach_tooltip([chk, lbl_val], tip)

        footer = ctk.CTkFrame(root, fg_color="transparent")
        footer.pack(fill="x")

        ctk.CTkButton(
            footer,
            text="キャンセル（適用せず閉じる）",
            width=200,
            height=38,
            fg_color="#475569",
            hover_color="#334155",
            command=self.destroy,
        ).pack(side="left")

        self.btn_apply = ctk.CTkButton(
            footer,
            text="✅ チェックした項目を適用",
            height=38,
            fg_color="#16A34A",
            hover_color="#15803D",
            font=(UI_FONT, 12, "bold"),
            command=self._on_apply,
        )
        self.btn_apply.pack(side="right", fill="x", expand=True, padx=(12, 0))

    def _select_all(self) -> None:
        for var in self.item_vars.values():
            var.set(True)
        self._update_apply_button_label()

    def _select_changed_only(self) -> None:
        for key, var in self.item_vars.items():
            var.set(bool(self.items_by_key[key].changed))
        self._update_apply_button_label()

    def _deselect_all(self) -> None:
        for var in self.item_vars.values():
            var.set(False)
        self._update_apply_button_label()

    def _update_apply_button_label(self) -> None:
        total = len(self.item_vars)
        selected_keys = [k for k, v in self.item_vars.items() if v.get()]
        selected_changed = sum(1 for k in selected_keys if self.items_by_key[k].changed)
        self.btn_apply.configure(
            text=f"✅ チェックした項目を適用 ({len(selected_keys)}/{total}項目 / うち変更 {selected_changed}項目)"
        )

    def _on_apply(self) -> None:
        updates: Dict[str, Any] = {}
        applied_items: List[AutoTuneItem] = []
        for item in self.report.items:
            if self.item_vars[item.key].get():
                updates[item.key] = item.recommended_value
                applied_items.append(item)
        self.on_apply_callback(updates, applied_items)
        self.destroy()


class BackendInstallDialog(ctk.CTkToplevel):
    """OpenVINO / NVIDIA CUDA 12.8 をオンデマンド導入・削除する進捗ダイアログ。"""

    def __init__(
        self,
        parent,
        action: str,
        title_text: str,
        on_done_callback: Callable[[bool, str, bool], None],
    ) -> None:
        super().__init__(parent)
        self.title("推論バックエンド管理")
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        w, h = 620, 390
        self.geometry(f"{w}x{h}+{max(20, (sw - w) // 2)}+{max(20, (sh - h) // 2)}")
        self.minsize(540, 340)
        self.transient(parent)
        self.grab_set()

        self.action = action
        self.on_done_callback = on_done_callback
        self.cancel_event = threading.Event()
        self._running = True

        root = ctk.CTkFrame(self)
        root.pack(fill="both", expand=True, padx=14, pady=12)

        ctk.CTkLabel(
            root, text=title_text, font=(UI_FONT, 13, "bold"), text_color="#38BDF8", anchor="w"
        ).pack(fill="x", padx=6, pady=(4, 6))

        self.lbl_status = ctk.CTkLabel(
            root, text="準備しています...", font=(UI_FONT, 11), anchor="w"
        )
        self.lbl_status.pack(fill="x", padx=6, pady=(0, 4))

        self.pbar = ctk.CTkProgressBar(root)
        self.pbar.set(0.05)
        self.pbar.pack(fill="x", padx=6, pady=(0, 8))

        self.txt_log = ctk.CTkTextbox(root, font=(MONO_FONT, 10))
        self.txt_log.pack(fill="both", expand=True, padx=6, pady=(0, 8))

        self.btn_close = ctk.CTkButton(
            root, text="中断する", width=110, fg_color="#475569", command=self._on_cancel
        )
        self.btn_close.pack(anchor="e", padx=6)

        self.protocol("WM_DELETE_WINDOW", self._on_cancel)
        self.after(80, self._start_worker)

    def _log(self, msg: str) -> None:
        def _do() -> None:
            try:
                self.txt_log.insert("end", msg + "\n")
                self.txt_log.see("end")
            except Exception:
                pass

        try:
            self.after(0, _do)
        except Exception:
            pass

    def _prog(self, ratio: float, text: str) -> None:
        def _do() -> None:
            try:
                self.pbar.set(max(0.0, min(1.0, ratio)))
                self.lbl_status.configure(text=text)
            except Exception:
                pass

        try:
            self.after(0, _do)
        except Exception:
            pass

    def _start_worker(self) -> None:
        def _worker() -> None:
            ok, msg, needs_restart = execute_backend_action(
                action=self.action,
                on_log=self._log,
                on_progress=self._prog,
                cancel_event=self.cancel_event,
            )

            def _finish() -> None:
                self._running = False
                self.lbl_status.configure(text=("✅ " if ok else "❌ ") + msg)
                self.btn_close.configure(
                    text="閉じる",
                    fg_color="#16A34A" if ok else "#475569",
                    state="normal",
                )
                self.on_done_callback(ok, msg, needs_restart)

            try:
                self.after(0, _finish)
            except Exception:
                pass

        threading.Thread(target=_worker, name="BackendInstaller", daemon=True).start()

    def _on_cancel(self) -> None:
        if self._running:
            self.cancel_event.set()
            self._log("⏹️ キャンセル要求を送信しました...")
            self.btn_close.configure(state="disabled")
        else:
            self.destroy()


class SurveillanceAIMonitorApp(ctk.CTk):
    """防犯カメラ AI 異常検知システム メインウィンドウ。"""

    TAB_MAIN = "🚀 メイン解析"
    TAB_PREVIEW = "🖼️ 画像プレビュー"
    TAB_CONFIG = "⚙️ 詳細設定"
    TAB_INFO = "ℹ️ 環境・情報"

    def __init__(self) -> None:
        ensure_stdio_for_windowed_exe()
        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("blue")

        super().__init__()

        self.title(f"{APP_TITLE} v{APP_VERSION}")
        self._apply_adaptive_geometry()

        self.data_dir = get_writable_data_dir()
        self.config_path = self.data_dir / "config.json"
        self.debug_log_path = self.data_dir / "surveillance_ai_debug.log"

        self._file_log_lock = threading.Lock()
        self._is_closing = False
        self._is_running = False
        self._is_auto_tuning = False
        self._debug_enabled = False
        self._pipeline: Optional[AnalysisPipeline] = None
        self._analysis_thread: Optional[threading.Thread] = None
        self._cached_vram_text = "--"
        self._gui_log_line_count = 0

        # 実行中にロック（グレーアウト＋ロックツールチップ）するウィジェット＆元スタイル管理
        self._lockable_widgets: List[Any] = []
        self._lockable_orig_styles: Dict[int, Dict[str, Any]] = {}
        self._lockable_tooltips: List[HoverTooltip] = []
        self._pending_progress: Optional[ProgressSnapshot] = None
        self._progress_flush_scheduled = False

        # 設定ロード（ハードウェア検出とパッケージ診断はウィンドウ即表示後にバックグラウンド実行）
        self.config_data: AppConfig = load_config(self.config_path)
        self._debug_enabled = bool(self.config_data.debug_mode)
        self.selected_target_classes: List[str] = list(self.config_data.target_classes)
        self._hw_ready = False
        self.default_hw_device = HardwareDevice(
            key="torch_cpu",
            label="CPU (検出中...)",
            backend="pytorch",
            device_arg="cpu",
            available=True,
            detail="ハードウェア構成をスキャン中...",
        )
        self.hw_devices: List[HardwareDevice] = [self.default_hw_device]
        self.hw_notes: List[str] = []
        self.hw_by_label: Dict[str, HardwareDevice] = {
            self.default_hw_device.label: self.default_hw_device
        }
        self.hw_by_key: Dict[str, HardwareDevice] = {
            self.default_hw_device.key: self.default_hw_device
        }
        self.device_check_vars: Dict[str, ctk.BooleanVar] = {}

        # タブ構築（タブ切替時にプレビュータブを activate/deactivate して非選択時負荷ゼロ）
        self.tabview = ctk.CTkTabview(self, command=self._on_tab_changed)
        self.tabview.pack(fill="both", expand=True, padx=10, pady=(8, 4))

        self.tab_main = self.tabview.add(self.TAB_MAIN)
        self.tab_preview = self.tabview.add(self.TAB_PREVIEW)
        self.tab_config = self.tabview.add(self.TAB_CONFIG)
        self.tab_info = self.tabview.add(self.TAB_INFO)

        self._build_main_tab()
        self._build_preview_tab()
        self._build_config_tab()
        self._build_info_tab()

        # 最下部リソース監視バー
        self.status_bar = ctk.CTkLabel(
            self,
            text="CPU: --% | RAM: --% | VRAM: --",
            anchor="w",
            font=(MONO_FONT, 11),
        )
        self.status_bar.pack(fill="x", side="bottom", padx=14, pady=(0, 6))

        self._apply_config_to_widgets(self.config_data)
        self.log(f"=== {APP_TITLE} v{APP_VERSION} 起動 ===")
        self.log("⏳ 推論ハードウェア（NPU / iGPU / CUDA / CPU）と環境を検出中...")

        # 検出完了まで解析開始・自動設定を一時ロック
        self.btn_start.configure(state="disabled")
        self.btn_auto_config.configure(state="disabled")
        self.lbl_progress.configure(text="⏳ ハードウェア構成を検出中...")

        self.protocol("WM_DELETE_WINDOW", self._on_close_window)
        self._start_async_startup_probe()
        self._start_vram_poller()
        self._schedule_resource_monitor()

    def _register_lockable(
        self,
        widgets_to_disable: List[Any],
        tooltip_targets: List[Any],
        tooltip_key: Optional[str] = None,
        custom_tooltip: Optional[str] = None,
    ) -> None:
        """実行中にグレーアウト＆ロックツールチップを付与するコントロール群を登録する。"""
        for w in widgets_to_disable:
            self._lockable_widgets.append(w)
            orig: Dict[str, Any] = {}
            for attr in ("fg_color", "text_color", "button_color", "border_color"):
                try:
                    orig[attr] = w.cget(attr)
                except Exception:
                    pass
            self._lockable_orig_styles[id(w)] = orig
        tip_text = custom_tooltip or (SETTING_TOOLTIPS.get(tooltip_key, "") if tooltip_key else "")
        if tip_text:
            self._lockable_tooltips.extend(attach_tooltip(tooltip_targets, tip_text))

    def _set_running_lock_state(self, locked: bool) -> None:
        """解析実行中に変更不可な項目を視覚的に明確にグレーアウト＆ロックツールチップ切替する。"""
        state = "disabled" if locked else "normal"
        for w in self._lockable_widgets:
            try:
                if locked:
                    kw: Dict[str, Any] = {"state": state}
                    if isinstance(w, (ctk.CTkEntry, ctk.CTkComboBox)):
                        kw["fg_color"] = "#1A202C"
                        kw["text_color"] = "#64748B"
                        kw["border_color"] = "#334155"
                        if isinstance(w, ctk.CTkComboBox):
                            kw["button_color"] = "#2D3748"
                    elif isinstance(w, ctk.CTkOptionMenu):
                        kw["fg_color"] = "#1E293B"
                        kw["text_color"] = "#64748B"
                        kw["button_color"] = "#2D3748"
                    elif isinstance(w, ctk.CTkButton):
                        kw["fg_color"] = "#334155"
                        kw["text_color"] = "#64748B"
                    w.configure(**kw)
                else:
                    orig = dict(self._lockable_orig_styles.get(id(w), {}))
                    orig["state"] = state
                    w.configure(**orig)
            except Exception:
                try:
                    w.configure(state=state)
                except Exception:
                    pass
        notice = LOCK_NOTICE_RUNNING if locked else None
        for tip in self._lockable_tooltips:
            tip.set_lock_notice(notice)

        # 実行中のライブ反映ボタンの見た目更新
        live_state = "normal" if locked else "disabled"
        try:
            self.btn_apply_live_config.configure(
                state=live_state,
                fg_color="#16A34A" if locked else "#334155",
            )
            self.btn_apply_prompt_live.configure(
                state=live_state,
                fg_color="#16A34A" if locked else "#334155",
            )
        except Exception:
            pass

    def _apply_adaptive_geometry(self) -> None:
        """Windows 11 高DPI（125%/150%）や小型ノートでもタスクバーに隠れないウィンドウサイズを設定する。"""
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        w = min(1080, max(880, sw - 80))
        h = min(840, max(580, sh - 96))
        x = max(20, (sw - w) // 2)
        y = max(12, (sh - h) // 2 - 10)
        self.geometry(f"{w}x{h}+{x}+{y}")
        self.minsize(880, 580)

    def _on_tab_changed(self) -> None:
        """画像プレビュータブが選択されている間だけプレビューをアクティブ化する。"""
        current = self.tabview.get()
        if current == self.TAB_PREVIEW:
            self.preview_widget.activate()
        else:
            self.preview_widget.deactivate()

    # --------------------------------------------------
    # Tab 1: メイン解析
    # --------------------------------------------------
    def _build_main_tab(self) -> None:
        parent = self.tab_main

        # 1. 入出力フォルダ（実行中は変更不可ロック）
        folder_frame = ctk.CTkFrame(parent)
        folder_frame.pack(fill="x", padx=8, pady=4)
        folder_frame.grid_columnconfigure(1, weight=1)

        lbl_vid = ctk.CTkLabel(folder_frame, text="動画フォルダ:", font=(UI_FONT, 12))
        lbl_vid.grid(row=0, column=0, padx=8, pady=5, sticky="w")
        self.entry_video_dir = ctk.CTkEntry(
            folder_frame, placeholder_text="録画動画が入っているフォルダを選択..."
        )
        self.entry_video_dir.grid(row=0, column=1, padx=4, pady=5, sticky="ew")
        self.btn_browse_video = ctk.CTkButton(
            folder_frame, text="参照", width=132, command=self._browse_video_dir
        )
        self.btn_browse_video.grid(row=0, column=2, padx=(4, 8), pady=5, sticky="e")
        self._register_lockable(
            [self.entry_video_dir, self.btn_browse_video],
            [lbl_vid, self.entry_video_dir, self.btn_browse_video],
            tooltip_key="video_dir",
        )

        lbl_save = ctk.CTkLabel(folder_frame, text="保存フォルダ:", font=(UI_FONT, 12))
        lbl_save.grid(row=1, column=0, padx=8, pady=5, sticky="w")
        self.entry_save_dir = ctk.CTkEntry(
            folder_frame, placeholder_text="異常画像とCSVログの保存先フォルダを選択..."
        )
        self.entry_save_dir.grid(row=1, column=1, padx=4, pady=5, sticky="ew")

        save_btn_box = ctk.CTkFrame(folder_frame, fg_color="transparent")
        save_btn_box.grid(row=1, column=2, padx=(4, 8), pady=5, sticky="e")
        self.btn_browse_save = ctk.CTkButton(
            save_btn_box, text="参照", width=72, command=self._browse_save_dir
        )
        self.btn_browse_save.pack(side="left", padx=(0, 4))
        ctk.CTkButton(
            save_btn_box,
            text="開く",
            width=56,
            fg_color="#475569",
            hover_color="#334155",
            command=self._open_save_dir,
        ).pack(side="left")
        self._register_lockable(
            [self.entry_save_dir, self.btn_browse_save],
            [lbl_save, self.entry_save_dir, self.btn_browse_save],
            tooltip_key="save_dir",
        )

        # 2. YOLO モデル（実行中ロック） & マルチハードウェア並列デバイス（実行中も動的変更OK！）
        hw_frame = ctk.CTkFrame(parent)
        hw_frame.pack(fill="x", padx=8, pady=4)
        hw_frame.grid_columnconfigure(1, weight=1)

        lbl_model = ctk.CTkLabel(hw_frame, text="YOLOモデル:", font=(UI_FONT, 12))
        lbl_model.grid(row=0, column=0, padx=8, pady=(6, 4), sticky="w")

        model_row = ctk.CTkFrame(hw_frame, fg_color="transparent")
        model_row.grid(row=0, column=1, padx=4, pady=(6, 4), sticky="ew")
        model_row.grid_columnconfigure(0, weight=1)

        self.combo_yolo_model = ctk.CTkComboBox(
            model_row, values=DEFAULT_YOLO_MODELS, width=220
        )
        self.combo_yolo_model.grid(row=0, column=0, sticky="ew")
        self.btn_model_browse = ctk.CTkButton(
            model_row,
            text="...",
            width=36,
            fg_color="#475569",
            command=self._browse_yolo_model,
        )
        self.btn_model_browse.grid(row=0, column=1, padx=(4, 0))
        self._register_lockable(
            [self.combo_yolo_model, self.btn_model_browse],
            [lbl_model, self.combo_yolo_model, self.btn_model_browse],
            tooltip_key="yolo_model",
        )

        self.btn_auto_config = ctk.CTkButton(
            hw_frame,
            text="🤖 AI自動最適設定",
            width=148,
            fg_color="#7C3AED",
            hover_color="#6D28D9",
            command=self._on_auto_config,
        )
        self.btn_auto_config.grid(row=0, column=2, padx=(10, 8), pady=(6, 4), sticky="e")
        self._register_lockable(
            [self.btn_auto_config],
            [self.btn_auto_config],
            tooltip_key="auto_config",
        )

        lbl_dev = ctk.CTkLabel(
            hw_frame, text="並列推論デバイス:", font=(UI_FONT, 12, "bold")
        )
        lbl_dev.grid(row=1, column=0, padx=8, pady=(2, 6), sticky="w")

        self.dev_checkbox_box = ctk.CTkFrame(hw_frame, fg_color="transparent")
        self.dev_checkbox_box.grid(row=1, column=1, columnspan=2, padx=4, pady=(2, 6), sticky="ew")
        attach_tooltip([lbl_dev, self.dev_checkbox_box], SETTING_TOOLTIPS["selected_device_keys"])

        ctk.CTkLabel(
            self.dev_checkbox_box,
            text="⏳ ハードウェア検出中...",
            text_color="#94A3B8",
            font=(UI_FONT, 11),
        ).pack(side="left", pady=2)

        # 3. 検出対象クラス & デバッグモード（実行中も変更OK）
        class_frame = ctk.CTkFrame(parent)
        class_frame.pack(fill="x", padx=8, pady=4)
        class_frame.grid_columnconfigure(2, weight=1)

        lbl_cls = ctk.CTkLabel(
            class_frame, text="検出対象クラス:", font=(UI_FONT, 12, "bold")
        )
        lbl_cls.grid(row=0, column=0, padx=8, pady=6, sticky="w")
        btn_cls = ctk.CTkButton(
            class_frame,
            text="🎯 クラス一覧・カスタム設定...",
            width=210,
            fg_color="#0284C7",
            hover_color="#0369A1",
            command=self._open_class_dialog,
        )
        btn_cls.grid(row=0, column=1, padx=4, pady=6, sticky="w")
        attach_tooltip([lbl_cls, btn_cls], SETTING_TOOLTIPS["target_classes"])

        self.lbl_classes_summary = ctk.CTkLabel(
            class_frame, text="", text_color="lightgray", anchor="w", font=(UI_FONT, 11)
        )
        self.lbl_classes_summary.grid(row=0, column=2, padx=10, pady=6, sticky="ew")

        self.chk_debug_var = ctk.BooleanVar(value=False)
        sw_debug = ctk.CTkSwitch(
            class_frame,
            text="🐞 デバッグログ保存",
            variable=self.chk_debug_var,
            command=self._on_debug_toggle,
        )
        sw_debug.grid(row=0, column=3, padx=10, pady=6, sticky="e")
        attach_tooltip(sw_debug, SETTING_TOOLTIPS["debug_mode"])

        # 4. AIプロンプト（実行中も即時反映ボタンで変更可能）
        prompt_frame = ctk.CTkFrame(parent)
        prompt_frame.pack(fill="x", padx=8, pady=4)

        prompt_hdr = ctk.CTkFrame(prompt_frame, fg_color="transparent")
        prompt_hdr.pack(fill="x", padx=8, pady=(4, 2))
        ctk.CTkLabel(
            prompt_hdr, text="AI解析プロンプト (LM Studio VLM 指示文):", font=(UI_FONT, 12)
        ).pack(side="left")
        ctk.CTkButton(
            prompt_hdr,
            text="既定に戻す",
            width=82,
            height=24,
            fg_color="#475569",
            command=self._reset_prompt_text,
        ).pack(side="right", padx=(4, 0))
        self.btn_apply_prompt_live = ctk.CTkButton(
            prompt_hdr,
            text="🔄 実行中へ反映",
            width=114,
            height=24,
            fg_color="#334155",
            state="disabled",
            command=self._apply_live_settings_now,
        )
        self.btn_apply_prompt_live.pack(side="right", padx=4)

        self.text_prompt = ctk.CTkTextbox(prompt_frame, height=74, font=(UI_FONT, 11))
        self.text_prompt.pack(fill="x", padx=8, pady=(0, 6))

        # 5. 実行制御（開始 / 一時停止・再開 / 停止） & 進捗 & リアルタイム処理速度メトリクス
        ctrl_frame = ctk.CTkFrame(parent)
        ctrl_frame.pack(fill="x", padx=8, pady=6)

        self.btn_start = ctk.CTkButton(
            ctrl_frame,
            text="▶ 解析開始",
            width=108,
            height=42,
            fg_color="#16A34A",
            hover_color="#15803D",
            font=(UI_FONT, 13, "bold"),
            command=self._start_analysis,
        )
        self.btn_start.pack(side="left", padx=(10, 4), pady=8)

        self.btn_pause = ctk.CTkButton(
            ctrl_frame,
            text="⏸ 一時停止",
            width=104,
            height=42,
            fg_color="#D97706",
            hover_color="#B45309",
            font=(UI_FONT, 12, "bold"),
            state="disabled",
            command=self._toggle_pause_analysis,
        )
        self.btn_pause.pack(side="left", padx=4, pady=8)

        self.btn_stop = ctk.CTkButton(
            ctrl_frame,
            text="■ 停止",
            width=78,
            height=42,
            fg_color="#DC2626",
            hover_color="#B91C1C",
            font=(UI_FONT, 13, "bold"),
            state="disabled",
            command=self._stop_analysis,
        )
        self.btn_stop.pack(side="left", padx=(4, 6), pady=8)

        prog_box = ctk.CTkFrame(ctrl_frame, fg_color="transparent")
        prog_box.pack(side="left", fill="x", expand=True, padx=10, pady=4)

        self.lbl_progress = ctk.CTkLabel(
            prog_box, text="待機中...", anchor="w", font=(UI_FONT, 11, "bold")
        )
        self.lbl_progress.pack(fill="x")

        self.progress_bar = ctk.CTkProgressBar(prog_box)
        self.progress_bar.set(0.0)
        self.progress_bar.pack(fill="x", pady=(3, 3))

        self.lbl_speed_metrics = ctk.CTkLabel(
            prog_box,
            text="⚡ YOLO: -- fps (-- ms/枚)  |  🤖 AI判定: -- 秒/枚",
            anchor="w",
            justify="left",
            height=18,
            font=(MONO_FONT, 11),
            text_color="#7DD3FC",
        )
        self.lbl_speed_metrics.pack(fill="x")

        self.lbl_queue_metrics = ctk.CTkLabel(
            prog_box,
            text="📦 待機キュー: 0/50  |  異常: 0  |  保存: 0",
            anchor="w",
            justify="left",
            height=18,
            font=(MONO_FONT, 11),
            text_color="#CBD5E1",
        )
        self.lbl_queue_metrics.pack(fill="x")

        # 6. ログ表示枠
        log_frame = ctk.CTkFrame(parent)
        log_frame.pack(fill="both", expand=True, padx=8, pady=4)

        log_hdr = ctk.CTkFrame(log_frame, fg_color="transparent")
        log_hdr.pack(fill="x", padx=8, pady=(4, 0))
        ctk.CTkLabel(log_hdr, text="実行ログ:", font=(UI_FONT, 11, "bold")).pack(side="left")
        ctk.CTkButton(
            log_hdr,
            text="ログ消去",
            width=74,
            height=22,
            fg_color="#475569",
            command=self._clear_log,
        ).pack(side="right")

        self.text_log = ctk.CTkTextbox(log_frame, font=(MONO_FONT, 11))
        self.text_log.pack(fill="both", expand=True, padx=8, pady=(4, 8))

    # --------------------------------------------------
    # Tab 2: 画像プレビュー（選択中のみ動作）
    # --------------------------------------------------
    def _build_preview_tab(self) -> None:
        self.preview_widget = ImagePreviewTab(
            self.tab_preview,
            get_save_dir=lambda: self.entry_save_dir.get().strip(),
        )
        self.preview_widget.pack(fill="both", expand=True)

    # --------------------------------------------------
    # Tab 3: 詳細設定（全項目ホバーツールチップ＋実行中ホットリロード＋変更不可ロック）
    # --------------------------------------------------
    def _build_config_tab(self) -> None:
        scroll = ctk.CTkScrollableFrame(self.tab_config)
        scroll.pack(fill="both", expand=True, padx=8, pady=8)

        # 上部案内＆実行中即時反映バー
        hint_bar = ctk.CTkFrame(scroll, fg_color="#1E293B")
        hint_bar.pack(fill="x", padx=6, pady=(2, 6))
        ctk.CTkLabel(
            hint_bar,
            text="💡 各項目にカーソルを合わせると詳細説明が表示されます。グレーアウト以外の項目は解析実行中も変更可能です。",
            text_color="#93C5FD",
            font=(UI_FONT, 11),
            anchor="w",
        ).pack(side="left", fill="x", expand=True, padx=10, pady=6)
        self.btn_apply_live_config = ctk.CTkButton(
            hint_bar,
            text="🔄 実行中の解析へ即時反映",
            width=180,
            height=28,
            fg_color="#334155",
            hover_color="#15803D",
            font=(UI_FONT, 11, "bold"),
            state="disabled",
            command=self._apply_live_settings_now,
        )
        self.btn_apply_live_config.pack(side="right", padx=8, pady=4)

        # A. LM Studio (VLM) 連携設定
        g_lm = ctk.CTkFrame(scroll)
        g_lm.pack(fill="x", padx=6, pady=6)
        g_lm.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            g_lm, text="🤖 LM Studio (VLM) 連携設定", font=(UI_FONT, 13, "bold")
        ).grid(row=0, column=0, columnspan=3, sticky="w", padx=10, pady=(8, 4))

        lbl_url = ctk.CTkLabel(g_lm, text="Endpoint URL:")
        lbl_url.grid(row=1, column=0, sticky="w", padx=10, pady=4)
        self.entry_lm_url = ctk.CTkEntry(g_lm)
        self.entry_lm_url.grid(row=1, column=1, sticky="ew", padx=6, pady=4)
        self._bind_live_entry(self.entry_lm_url)
        btn_test_lm = ctk.CTkButton(
            g_lm, text="接続テスト", width=110, fg_color="#475569", command=self._on_test_lm
        )
        btn_test_lm.grid(row=1, column=2, padx=(4, 10), pady=4)
        attach_tooltip([lbl_url, self.entry_lm_url], SETTING_TOOLTIPS["lm_url"])

        lbl_lm_model = ctk.CTkLabel(g_lm, text="VLMモデル名:")
        lbl_lm_model.grid(row=2, column=0, sticky="w", padx=10, pady=4)
        self.combo_lm_model = ctk.CTkComboBox(
            g_lm, values=["google/gemma-4-e4b"], command=lambda _v: self._sync_live_config_if_running()
        )
        self.combo_lm_model.grid(row=2, column=1, sticky="ew", padx=6, pady=4)
        btn_fetch_lm = ctk.CTkButton(
            g_lm,
            text="モデル自動取得",
            width=110,
            fg_color="#059669",
            hover_color="#047857",
            command=self._on_fetch_lm_models,
        )
        btn_fetch_lm.grid(row=2, column=2, padx=(4, 10), pady=4)
        attach_tooltip(
            [lbl_lm_model, self.combo_lm_model, btn_fetch_lm], SETTING_TOOLTIPS["lm_model"]
        )

        lm_nums = ctk.CTkFrame(g_lm, fg_color="transparent")
        lm_nums.grid(row=3, column=0, columnspan=3, sticky="ew", padx=10, pady=(4, 6))

        self.entry_vlm_batch = self._add_labeled_entry(
            lm_nums, "1回最大バッチ枚数:", 0, 0, tooltip_key="vlm_batch_size", hot_reload=True
        )
        self.entry_vlm_queue_max = self._add_labeled_entry(
            lm_nums,
            "AI処理待ちキュー上限(件):",
            0,
            2,
            tooltip_key="vlm_queue_max_size",
            lock_while_running=True,
        )
        self.entry_max_img_size = self._add_labeled_entry(
            lm_nums, "画像リサイズ最大長(px):", 1, 0, tooltip_key="max_img_size", hot_reload=True
        )
        self.entry_max_tokens = self._add_labeled_entry(
            lm_nums, "Max Tokens:", 1, 2, tooltip_key="max_tokens", hot_reload=True
        )
        self.entry_vlm_timeout = self._add_labeled_entry(
            lm_nums, "APIタイムアウト(秒):", 2, 0, tooltip_key="vlm_timeout_sec", hot_reload=True
        )

        self.chk_disable_thinking_var = ctk.BooleanVar(value=True)
        chk_think = ctk.CTkCheckBox(
            g_lm,
            text="⚡ 高速モード: AIの思考プロセスを抑制して高速応答する (reasoning_effort=none / 推奨)",
            variable=self.chk_disable_thinking_var,
            command=self._sync_live_config_if_running,
        )
        chk_think.grid(row=4, column=0, columnspan=3, sticky="w", padx=12, pady=(0, 10))
        attach_tooltip(chk_think, SETTING_TOOLTIPS["disable_thinking"])

        # B. 静止物体フィルタ & アダプティブ制御 & 保存ルール（すべて実行中ホットリロード対応）
        g_flt = ctk.CTkFrame(scroll)
        g_flt.pack(fill="x", padx=6, pady=6)
        ctk.CTkLabel(
            g_flt, text="🛑 誤検知抑制・静止物体フィルタ・保存設定", font=(UI_FONT, 13, "bold")
        ).pack(anchor="w", padx=10, pady=(8, 4))

        self.chk_ignore_static_var = ctk.BooleanVar(value=True)
        chk_static = ctk.CTkCheckBox(
            g_flt,
            text="静止物体（駐車車両など動かない物体）を VLM 送信から除外する",
            variable=self.chk_ignore_static_var,
            command=self._sync_live_config_if_running,
        )
        chk_static.pack(anchor="w", padx=14, pady=4)
        attach_tooltip(chk_static, SETTING_TOOLTIPS["ignore_static_objects"])

        self.chk_protect_person_var = ctk.BooleanVar(value=True)
        chk_person = ctk.CTkCheckBox(
            g_flt,
            text="人物 (person) は立ち止まっていても静止除外しない（滞留・侵入の見逃し防止・推奨）",
            variable=self.chk_protect_person_var,
            command=self._sync_live_config_if_running,
        )
        chk_person.pack(anchor="w", padx=28, pady=4)
        attach_tooltip(chk_person, SETTING_TOOLTIPS["protect_static_person"])

        flt_row = ctk.CTkFrame(g_flt, fg_color="transparent")
        flt_row.pack(fill="x", padx=14, pady=4)
        self.entry_min_move = self._add_labeled_entry(
            flt_row, "最小移動量閾値(px):", 0, 0, tooltip_key="min_move_dist_px", hot_reload=True
        )

        self.chk_adaptive_var = ctk.BooleanVar(value=False)
        chk_adapt = ctk.CTkCheckBox(
            g_flt,
            text="LM Studio の判定に応じて YOLO 信頼度閾値を自動調整する（上限付き・自動回復あり）",
            variable=self.chk_adaptive_var,
            command=self._sync_live_config_if_running,
        )
        chk_adapt.pack(anchor="w", padx=14, pady=4)
        attach_tooltip(chk_adapt, SETTING_TOOLTIPS["use_adaptive_threshold"])

        self.chk_save_person_normal_var = ctk.BooleanVar(value=False)
        chk_save_p = ctk.CTkCheckBox(
            g_flt,
            text="AI判定が「異常なし」でも人物検知フレームを PERSON_ として補完保存する",
            variable=self.chk_save_person_normal_var,
            command=self._sync_live_config_if_running,
        )
        chk_save_p.pack(anchor="w", padx=14, pady=(4, 10))
        attach_tooltip(chk_save_p, SETTING_TOOLTIPS["save_person_on_normal"])

        # C. YOLO 検出 & OpenVINO 設定
        g_yolo = ctk.CTkFrame(scroll)
        g_yolo.pack(fill="x", padx=6, pady=6)
        ctk.CTkLabel(
            g_yolo, text="🔍 YOLO 検出 & OpenVINO キャッシュ設定", font=(UI_FONT, 13, "bold")
        ).pack(anchor="w", padx=10, pady=(8, 4))

        yolo_grid = ctk.CTkFrame(g_yolo, fg_color="transparent")
        yolo_grid.pack(fill="x", padx=10, pady=(2, 10))
        self.entry_base_conf = self._add_labeled_entry(
            yolo_grid,
            "初期信頼度閾値 (0.05-0.95):",
            0,
            0,
            tooltip_key="base_yolo_conf",
            hot_reload=True,
        )
        self.entry_min_area = self._add_labeled_entry(
            yolo_grid,
            "最小検出面積比 (0.0001-0.5):",
            0,
            2,
            tooltip_key="min_area_ratio",
            hot_reload=True,
        )
        self.entry_imgsz = self._add_labeled_entry(
            yolo_grid,
            "推論入力サイズ (imgsz):",
            1,
            0,
            tooltip_key="yolo_imgsz",
            lock_while_running=True,
        )

        lbl_ov = ctk.CTkLabel(yolo_grid, text="OpenVINO量子化:")
        lbl_ov.grid(row=1, column=2, sticky="w", padx=(18, 6), pady=4)
        self.combo_ov_precision = ctk.CTkOptionMenu(
            yolo_grid, values=OPENVINO_PRECISION_OPTIONS, width=210
        )
        self.combo_ov_precision.grid(row=1, column=3, sticky="w", padx=4, pady=4)
        self._register_lockable(
            [self.combo_ov_precision],
            [lbl_ov, self.combo_ov_precision],
            tooltip_key="openvino_precision",
        )

        # D. サンプリング & イベント区切り設定（すべて実行中ホットリロード対応）
        g_smp = ctk.CTkFrame(scroll)
        g_smp.pack(fill="x", padx=6, pady=6)
        ctk.CTkLabel(
            g_smp, text="⏱️ フレームサンプリング & 動的追跡設定", font=(UI_FONT, 13, "bold")
        ).pack(anchor="w", padx=10, pady=(8, 4))

        smp_grid = ctk.CTkFrame(g_smp, fg_color="transparent")
        smp_grid.pack(fill="x", padx=10, pady=(2, 10))
        self.entry_normal_int = self._add_labeled_entry(
            smp_grid,
            "通常時サンプリング(秒):",
            0,
            0,
            tooltip_key="normal_interval_sec",
            hot_reload=True,
        )
        self.entry_high_int = self._add_labeled_entry(
            smp_grid,
            "検知時サンプリング(秒/0で全):",
            0,
            2,
            tooltip_key="high_interval_sec",
            hot_reload=True,
        )
        self.entry_track_dur = self._add_labeled_entry(
            smp_grid,
            "検知時追跡時間(秒):",
            1,
            0,
            tooltip_key="tracking_duration_sec",
            hot_reload=True,
        )
        self.entry_collect_int = self._add_labeled_entry(
            smp_grid,
            "VLM最小収集間隔(秒):",
            1,
            2,
            tooltip_key="min_collect_interval_sec",
            hot_reload=True,
        )
        self.entry_event_gap = self._add_labeled_entry(
            smp_grid,
            "別イベント区切り時間差(秒):",
            2,
            0,
            tooltip_key="event_gap_flush_sec",
            hot_reload=True,
        )

        # 設定操作ボタン
        btn_row = ctk.CTkFrame(scroll, fg_color="transparent")
        btn_row.pack(fill="x", padx=6, pady=10)
        ctk.CTkButton(
            btn_row,
            text="💾 現在の設定を保存 (config.json)",
            fg_color="#0284C7",
            command=self._on_save_config_clicked,
        ).pack(side="left", padx=4)
        self.btn_reset_config = ctk.CTkButton(
            btn_row,
            text="↩ 詳細設定を初期値にリセット",
            fg_color="#475569",
            command=self._on_reset_config_clicked,
        )
        self.btn_reset_config.pack(side="left", padx=8)
        self._register_lockable(
            [self.btn_reset_config],
            [self.btn_reset_config],
            custom_tooltip="詳細設定をすべて初期値に戻します（フォルダ設定は保持されます）。",
        )

    def _bind_live_entry(self, entry: ctk.CTkEntry) -> None:
        """数値・テキスト入力欄で Enter またはフォーカス離脱時に実行中反映を自動同期する。"""
        entry.bind("<Return>", lambda _e: self._sync_live_config_if_running())
        entry.bind("<FocusOut>", lambda _e: self._sync_live_config_if_running())

    def _add_labeled_entry(
        self,
        parent,
        label_text: str,
        row: int,
        col: int,
        width: int = 96,
        tooltip_key: Optional[str] = None,
        lock_while_running: bool = False,
        hot_reload: bool = False,
    ) -> ctk.CTkEntry:
        lbl = ctk.CTkLabel(parent, text=label_text)
        lbl.grid(row=row, column=col, sticky="w", padx=(14 if col > 0 else 4, 6), pady=4)
        entry = ctk.CTkEntry(parent, width=width)
        entry.grid(row=row, column=col + 1, sticky="w", padx=4, pady=4)
        if lock_while_running:
            self._register_lockable([entry], [lbl, entry], tooltip_key=tooltip_key)
        elif tooltip_key and tooltip_key in SETTING_TOOLTIPS:
            attach_tooltip([lbl, entry], SETTING_TOOLTIPS[tooltip_key])
        if hot_reload:
            self._bind_live_entry(entry)
        return entry

    # --------------------------------------------------
    # Tab 4: 環境・情報
    # --------------------------------------------------
    def _build_info_tab(self) -> None:
        scroll = ctk.CTkScrollableFrame(self.tab_info)
        scroll.pack(fill="both", expand=True, padx=10, pady=10)

        ctk.CTkLabel(
            scroll,
            text=f"{APP_TITLE}  v{APP_VERSION}",
            font=(UI_FONT, 16, "bold"),
        ).pack(anchor="w", padx=10, pady=(6, 10))

        hw_box = ctk.CTkFrame(scroll)
        hw_box.pack(fill="x", padx=8, pady=6)
        ctk.CTkLabel(
            hw_box, text="🖥️ 検出された推論ハードウェア", font=(UI_FONT, 13, "bold")
        ).pack(anchor="w", padx=10, pady=(8, 4))

        self.text_hw_report = ctk.CTkTextbox(hw_box, height=120, font=(MONO_FONT, 11))
        self.text_hw_report.insert("1.0", "ハードウェア構成を検出中です...")
        self.text_hw_report.configure(state="disabled")
        self.text_hw_report.pack(fill="x", padx=10, pady=(0, 10))

        # オンデマンド推論バックエンド管理カード (OpenVINO / NVIDIA CUDA 12.8)
        be_box = ctk.CTkFrame(scroll)
        be_box.pack(fill="x", padx=8, pady=6)
        be_hdr = ctk.CTkFrame(be_box, fg_color="transparent")
        be_hdr.pack(fill="x", padx=10, pady=(8, 4))
        ctk.CTkLabel(
            be_hdr,
            text="⚡ 推論バックエンド管理（オンデマンド導入・軽量化）",
            font=(UI_FONT, 13, "bold"),
        ).pack(side="left")
        ctk.CTkLabel(
            be_hdr,
            text="※必要なアクセラレータだけ後から追加ダウンロードできます",
            text_color="#94A3B8",
            font=(UI_FONT, 10),
        ).pack(side="right")

        ov_row = ctk.CTkFrame(be_box, fg_color="#1E293B")
        ov_row.pack(fill="x", padx=10, pady=4)
        self.lbl_be_ov_status = ctk.CTkLabel(
            ov_row,
            text="OpenVINO (Intel NPU / iGPU / CPU 高速化): 確認中...",
            anchor="w",
            font=(UI_FONT, 11),
        )
        self.lbl_be_ov_status.pack(side="left", fill="x", expand=True, padx=10, pady=7)
        self.btn_be_ov_action = ctk.CTkButton(
            ov_row,
            text="確認中",
            width=165,
            fg_color="#475569",
            state="disabled",
            command=self._on_be_ov_clicked,
        )
        self.btn_be_ov_action.pack(side="right", padx=8, pady=5)

        cu_row = ctk.CTkFrame(be_box, fg_color="#1E293B")
        cu_row.pack(fill="x", padx=10, pady=(4, 10))
        self.lbl_be_cuda_status = ctk.CTkLabel(
            cu_row,
            text="NVIDIA CUDA (13 / 12.8 自動判定): 確認中...",
            anchor="w",
            font=(UI_FONT, 11),
        )
        self.lbl_be_cuda_status.pack(side="left", fill="x", expand=True, padx=10, pady=7)
        self.btn_be_cuda_upgrade = ctk.CTkButton(
            cu_row,
            text="",
            width=152,
            fg_color="#7C3AED",
            hover_color="#6D28D9",
            command=lambda: self._on_request_backend_action("install_cuda"),
        )
        self.btn_be_cuda_action = ctk.CTkButton(
            cu_row,
            text="確認中",
            width=165,
            fg_color="#475569",
            state="disabled",
            command=self._on_be_cuda_clicked,
        )
        self.btn_be_cuda_action.pack(side="right", padx=8, pady=5)
        self._backend_status: Optional[BackendStatus] = None

        pkg_box = ctk.CTkFrame(scroll)
        pkg_box.pack(fill="x", padx=8, pady=6)

        pkg_hdr = ctk.CTkFrame(pkg_box, fg_color="transparent")
        pkg_hdr.pack(fill="x", padx=10, pady=(8, 4))
        ctk.CTkLabel(
            pkg_hdr, text="📦 依存ライブラリ環境チェック", font=(UI_FONT, 13, "bold")
        ).pack(side="left")
        ctk.CTkButton(
            pkg_hdr,
            text="再チェック",
            width=96,
            fg_color="#475569",
            command=self._refresh_package_report,
        ).pack(side="right")

        self.text_pkg_report = ctk.CTkTextbox(pkg_box, height=160, font=(MONO_FONT, 11))
        self.text_pkg_report.insert("1.0", "環境チェックを実行中です...")
        self.text_pkg_report.configure(state="disabled")
        self.text_pkg_report.pack(fill="x", padx=10, pady=(0, 10))

        meta_box = ctk.CTkFrame(scroll)
        meta_box.pack(fill="x", padx=8, pady=6)
        ctk.CTkLabel(
            meta_box,
            text=(
                f"ライセンス: GNU Affero General Public License v3.0 (AGPL-3.0)\n"
                f"法的通知: 本ソフトウェアは完全無保証 (WITHOUT ANY WARRANTY) で提供されます。\n"
                f"          AGPL-3.0 の条件下で複製・改変・再配布が可能です（詳細は同梱の LICENSE / THIRD_PARTY_NOTICES.md を参照）。\n"
                f"データ保存先: {self.data_dir}\n"
                f"GitHub: {GITHUB_URL}"
            ),
            justify="left",
            anchor="w",
            font=(UI_FONT, 11),
        ).pack(anchor="w", padx=10, pady=(10, 6))

        lic_btn_row = ctk.CTkFrame(meta_box, fg_color="transparent")
        lic_btn_row.pack(fill="x", padx=10, pady=(0, 10))
        ctk.CTkButton(
            lic_btn_row,
            text="📄 LICENSE (AGPL-3.0) を開く",
            width=190,
            height=28,
            fg_color="#475569",
            hover_color="#334155",
            command=lambda: self._open_doc_file("LICENSE"),
        ).pack(side="left", padx=(0, 8))
        ctk.CTkButton(
            lic_btn_row,
            text="📄 THIRD_PARTY_NOTICES を開く",
            width=210,
            height=28,
            fg_color="#475569",
            hover_color="#334155",
            command=lambda: self._open_doc_file("THIRD_PARTY_NOTICES.md"),
        ).pack(side="left")

    def _start_async_startup_probe(self) -> None:
        """ウィンドウ即表示後にバックグラウンドでハードウェア検出とパッケージ診断を行う。"""

        def _worker() -> None:
            devs, default_dev, notes = detect_hardware_devices()
            pkg_report = check_required_packages()
            be_status = get_backend_status()

            def _apply_probe_results() -> None:
                if self._is_closing:
                    return
                self.hw_devices = devs
                self.default_hw_device = default_dev
                self.hw_notes = notes
                self.hw_by_label = {d.label: d for d in devs if d.available}
                self.hw_by_key = {d.key: d for d in devs if d.available}
                self._backend_status = be_status
                self._hw_ready = True

                self._rebuild_device_checkboxes()
                self._update_hw_report_box()
                self._update_backend_manager_card(be_status)
                self._render_package_report(pkg_report)

                if not self._is_running and not self._is_auto_tuning:
                    self.btn_start.configure(state="normal")
                    self.btn_auto_config.configure(state="normal")
                    self.lbl_progress.configure(text="待機中...")

                self._log_startup_diagnostics()

            if not self._is_closing:
                try:
                    self.after(0, _apply_probe_results)
                except Exception:
                    pass

        threading.Thread(target=_worker, name="StartupHwProbe", daemon=True).start()

    def _rebuild_device_checkboxes(self) -> None:
        for child in self.dev_checkbox_box.winfo_children():
            child.destroy()
        self.device_check_vars.clear()

        valid_keys = [k for k in self.config_data.selected_device_keys if k in self.hw_by_key]
        if not valid_keys:
            if self.config_data.device_label in self.hw_by_label:
                valid_keys = [self.hw_by_label[self.config_data.device_label].key]
            else:
                valid_keys = [self.default_hw_device.key]

        short_labels = {
            "ov_npu": "Intel NPU",
            "ov_gpu": "Intel iGPU",
            "cuda": "NVIDIA dGPU (CUDA)",
            "ov_cpu": "CPU (OpenVINO)",
            "torch_cpu": "CPU (PyTorch)",
        }
        for dev in self.hw_devices:
            if dev.available:
                var = ctk.BooleanVar(value=(dev.key in valid_keys))
                self.device_check_vars[dev.key] = var
                chk = ctk.CTkCheckBox(
                    self.dev_checkbox_box,
                    text=short_labels.get(dev.key, dev.label),
                    variable=var,
                    font=(UI_FONT, 11),
                    width=20,
                    command=lambda k=dev.key: self._on_device_checkbox_toggled(k),
                )
                chk.pack(side="left", padx=(0, 14), pady=2)
                tip_extra = (
                    f"【{dev.label}】\n"
                    f"バックエンド: {dev.backend} (device='{dev.device_arg}')\n"
                    f"ハードウェア: {dev.detail}\n\n"
                    + SETTING_TOOLTIPS["selected_device_keys"]
                )
                attach_tooltip(chk, tip_extra)
            elif dev.install_backend:
                rec_cu_lbl = (
                    self._backend_status.recommended_cuda.label
                    if self._backend_status is not None
                    else "CUDA"
                )
                btn_label = (
                    f"⬇ {rec_cu_lbl}導入 (~2.8GB)"
                    if dev.install_backend == "cuda"
                    else "⬇ OpenVINO導入 (~250MB)"
                )
                action_name = (
                    "install_cuda" if dev.install_backend == "cuda" else "install_openvino"
                )
                btn_dl = ctk.CTkButton(
                    self.dev_checkbox_box,
                    text=btn_label,
                    height=26,
                    width=172,
                    fg_color="#7C3AED" if dev.install_backend == "cuda" else "#0284C7",
                    hover_color="#6D28D9" if dev.install_backend == "cuda" else "#0369A1",
                    font=(UI_FONT, 11, "bold"),
                    command=lambda act=action_name: self._on_request_backend_action(act),
                )
                btn_dl.pack(side="left", padx=(0, 10), pady=2)
                attach_tooltip(
                    btn_dl,
                    f"【{dev.label} — オンデマンド導入】\n"
                    f"{dev.detail}\n"
                    "クリックすると実行PCに最適なランタイムを自動判定してダウンロード・有効化します。",
                )

    def _update_backend_manager_card(self, status: BackendStatus) -> None:
        if status.openvino_installed:
            self.lbl_be_ov_status.configure(
                text=f"✅ OpenVINO (Intel NPU / iGPU / CPU 高速化): 導入済み (v{status.openvino_version})",
                text_color="#4ADE80",
            )
            self.btn_be_ov_action.configure(
                text="🗑 削除して軽量化",
                fg_color="#475569",
                hover_color="#334155",
                state="normal",
            )
        else:
            self.lbl_be_ov_status.configure(
                text="⬜ OpenVINO (Intel NPU / iGPU / CPU 高速化): 未導入（約 250 MB）",
                text_color="#E2E8F0",
            )
            self.btn_be_ov_action.configure(
                text="⬇ OpenVINO を導入",
                fg_color="#0284C7",
                hover_color="#0369A1",
                state="normal",
            )

        rec_cu = status.recommended_cuda
        try:
            self.btn_be_cuda_upgrade.pack_forget()
        except Exception:
            pass

        if status.cuda_installed:
            gpu_txt = f" / {status.nvidia_gpu_name}" if status.nvidia_gpu_name else ""
            cur_tag = (status.torch_version or "").lower()
            can_upgrade_13 = (
                status.nvidia_gpu_name is not None
                and rec_cu.tag.startswith("cu13")
                and "+cu13" not in cur_tag
            )
            extra_hint = f"  [推奨: {rec_cu.label} 対応可]" if can_upgrade_13 else ""
            self.lbl_be_cuda_status.configure(
                text=f"✅ NVIDIA CUDA: 導入済み (torch {status.torch_version}{gpu_txt}){extra_hint}",
                text_color="#4ADE80",
            )
            if can_upgrade_13:
                self.btn_be_cuda_upgrade.configure(
                    text=f"⬆ {rec_cu.label} へ更新",
                    state="normal",
                )
                self.btn_be_cuda_upgrade.pack(side="right", padx=(0, 4), pady=5)
            self.btn_be_cuda_action.configure(
                text="↩ 軽量 CPU 版へ切替",
                fg_color="#475569",
                hover_color="#334155",
                state="normal",
            )
        elif status.nvidia_gpu_name:
            drv_txt = f"Driver {status.nvidia_driver_version}" if status.nvidia_driver_version else ""
            cc_txt = f" / CC {status.nvidia_compute_cap}" if status.nvidia_compute_cap else ""
            detail_s = f" ({drv_txt}{cc_txt})" if drv_txt else ""
            self.lbl_be_cuda_status.configure(
                text=f"⬜ NVIDIA {rec_cu.label} [自動判定]: 未導入 — {status.nvidia_gpu_name}{detail_s}",
                text_color="#FDE68A",
            )
            self.btn_be_cuda_action.configure(
                text=f"⬇ {rec_cu.label} を導入 (~2.8GB)",
                fg_color="#7C3AED",
                hover_color="#6D28D9",
                state="normal",
            )
        else:
            self.lbl_be_cuda_status.configure(
                text="— NVIDIA CUDA: NVIDIA GPU 未検出のため不要（軽量 CPU 版のまま動作）",
                text_color="#94A3B8",
            )
            self.btn_be_cuda_action.configure(
                text="GPU 未検出",
                fg_color="#334155",
                state="disabled",
            )

    def _on_be_ov_clicked(self) -> None:
        if self._backend_status is None:
            return
        act = "remove_openvino" if self._backend_status.openvino_installed else "install_openvino"
        self._on_request_backend_action(act)

    def _on_be_cuda_clicked(self) -> None:
        if self._backend_status is None:
            return
        act = "switch_torch_cpu" if self._backend_status.cuda_installed else "install_cuda"
        self._on_request_backend_action(act)

    def _on_request_backend_action(self, action: str) -> None:
        if self._is_running or self._is_auto_tuning:
            messagebox.showinfo(
                "実行中のため操作不可",
                "解析または自動設定の実行中です。停止してからバックエンドを変更してください。",
            )
            return

        if getattr(sys, "frozen", False):
            messagebox.showinfo(
                "オフライン同梱版",
                "現在オフライン同梱 EXE で実行中のため、オンデマンド導入にはランチャー版 EXE または Python 環境をご利用ください。",
            )
            return

        rec_cu = (
            self._backend_status.recommended_cuda
            if self._backend_status is not None
            else get_backend_status().recommended_cuda
        )
        confirm_map = {
            "install_openvino": (
                "OpenVINO のオンデマンド導入",
                "OpenVINO ランタイム（約 250 MB）をダウンロードして導入しますか？\n"
                "導入後は Intel NPU / Intel iGPU / CPU での YOLO 推論が高速化します。",
                "⚡ OpenVINO ランタイムをダウンロード＆導入中 (約 250 MB)",
            ),
            "remove_openvino": (
                "OpenVINO の削除",
                "OpenVINO パッケージを削除して約 250 MB のディスク容量を解放しますか？",
                "🗑 OpenVINO ランタイムを削除中...",
            ),
            "install_cuda": (
                f"NVIDIA {rec_cu.label} のオンデマンド導入",
                f"お使いの PC に最適な NVIDIA {rec_cu.label} ({rec_cu.tag}) 対応 PyTorch（約 2.8 GB）をダウンロードして導入しますか？\n"
                f"判定根拠: {rec_cu.reason}\n"
                "通信環境によっては数分かかります。",
                f"⚡ NVIDIA {rec_cu.label} ({rec_cu.tag}) ランタイムをダウンロード＆導入中 (約 2.8 GB)",
            ),
            "switch_torch_cpu": (
                "軽量 CPU 版 PyTorch へ切り替え",
                "CUDA 版 PyTorch を軽量 CPU 版（約 180 MB）へ切り替えて約 3.5 GB の容量を解放しますか？",
                "↩ 軽量 CPU 版 PyTorch へ切り替え中...",
            ),
        }
        if action not in confirm_map:
            return
        dlg_title, dlg_msg, progress_title = confirm_map[action]
        if not messagebox.askyesno(dlg_title, dlg_msg):
            return

        # Windows で torch DLL が既にプロセス内へロード済みの場合、ファイルロックを避けるため
        # 外部ランチャーへ引き継いで「終了 -> 安全に更新 -> 自動再起動」する
        needs_external_torch_swap = action in ("install_cuda", "switch_torch_cpu") and (
            "torch" in sys.modules
        )
        if needs_external_torch_swap:
            if not messagebox.askyesno(
                "自動再起動による安全更新",
                "PyTorch の DLL を安全に差し替えるため、アプリを一度終了してバックエンド更新ウィンドウを起動し、完了後に自動再起動します。\n続行しますか？",
            ):
                return
            launcher_exe_env = os.environ.get("SURVEILLANCE_LAUNCHER_EXE", "").strip()
            launcher_exe = Path(launcher_exe_env) if launcher_exe_env else None
            entry_script = get_app_base_dir() / "yolo_ai_monitor_gui.py"
            launched = launch_deferred_backend_updater(
                action=action,
                relaunch_script=entry_script,
                wait_pid=os.getpid(),
                launcher_exe=launcher_exe,
            )
            if launched:
                try:
                    save_config(self._collect_config_from_ui(), self.config_path)
                except Exception:
                    pass
                self._is_closing = True
                self.destroy()
                return
            self.log("⚠️ 外部アップデータの起動に失敗したため、このウィンドウ内で直接実行を試みます。")

        def _on_done(ok: bool, msg: str, needs_restart: bool) -> None:
            self.log(f"{'✅' if ok else '❌'} [バックエンド管理] {msg}")
            if ok:
                if needs_restart:
                    messagebox.showinfo(
                        "反映のため再起動を推奨",
                        f"{msg}\n\n変更を完全に反映するため、アプリを再起動してください。",
                    )
                else:
                    self.log("🔄 ハードウェア構成を再スキャンしています...")
                    self._start_async_startup_probe()

        BackendInstallDialog(self, action, progress_title, _on_done)

    def _on_device_checkbox_toggled(self, toggled_key: str) -> None:
        """並列推論デバイスチェック変更時：解析実行中ならリアルタイムに追加／離脱させる。"""
        selected_devices = [
            dev for dev in self.hw_devices
            if dev.available and self.device_check_vars.get(dev.key) and self.device_check_vars[dev.key].get()
        ]
        if not selected_devices:
            # 最低 1 基は維持する
            if toggled_key in self.device_check_vars:
                self.device_check_vars[toggled_key].set(True)
            self.log("⚠️ 並列推論デバイスは最低 1 基以上選択する必要があります。")
            return

        if self._is_running and self._pipeline is not None:
            self._pipeline.update_active_devices(selected_devices)
            save_config(self._collect_config_from_ui(), self.config_path)

    def _update_hw_report_box(self) -> None:
        hw_lines = []
        for dev in self.hw_devices:
            if not dev.available:
                mark = "未導入"
            elif dev.key == self.default_hw_device.key:
                mark = "★既定"
            else:
                mark = "  利用可"
            hw_lines.append(
                f"[{mark}] {dev.label}  (backend={dev.backend}, device='{dev.device_arg}')  {dev.detail}"
            )
        if self.hw_notes:
            hw_lines.append("")
            hw_lines.extend([f"※ {n}" for n in self.hw_notes])
        self.text_hw_report.configure(state="normal")
        self.text_hw_report.delete("1.0", "end")
        self.text_hw_report.insert("1.0", "\n".join(hw_lines))
        self.text_hw_report.configure(state="disabled")

    def _render_package_report(self, report: List[Dict[str, str]]) -> None:
        lines = [f"{'パッケージ':<18} {'状態':<16} {'バージョン'}", "-" * 56]
        missing = []
        for row in report:
            lines.append(f"{row['package']:<18} {row['status']:<16} {row['version']}")
            if row["status"] != "OK" and not row["status"].startswith("任意"):
                missing.append(row["package"])
        if missing:
            lines.append("")
            lines.append("不足パッケージの導入コマンド:")
            lines.append(f"  pip install {' '.join(missing)}")
        else:
            lines.append("\n✅ すべての必須ライブラリが正常に導入されています。")

        self.text_pkg_report.configure(state="normal")
        self.text_pkg_report.delete("1.0", "end")
        self.text_pkg_report.insert("1.0", "\n".join(lines))
        self.text_pkg_report.configure(state="disabled")

    def _open_doc_file(self, filename: str) -> None:
        base = get_app_base_dir()
        for candidate in (base / filename, base.parent / filename):
            if candidate.is_file():
                try:
                    if os.name == "nt":
                        os.startfile(str(candidate))  # type: ignore[attr-defined]
                    else:
                        open_folder_in_explorer(candidate.parent)
                    return
                except Exception:
                    break
        messagebox.showinfo("ファイル未検出", f"{filename} が見つかりませんでした。\nGitHub リポジトリをご参照ください:\n{GITHUB_URL}")

    def _refresh_package_report(self) -> None:
        self._render_package_report(check_required_packages())

    # --------------------------------------------------
    # 設定の読み込み・収集・反映・実行中ホットリロード
    # --------------------------------------------------
    def _apply_config_to_widgets(self, cfg: AppConfig) -> None:
        self._set_entry(self.entry_video_dir, cfg.video_dir)
        self._set_entry(self.entry_save_dir, cfg.save_dir)

        valid_keys = [k for k in cfg.selected_device_keys if k in self.device_check_vars]
        if not valid_keys:
            if cfg.device_label in self.hw_by_label:
                valid_keys = [self.hw_by_label[cfg.device_label].key]
            else:
                valid_keys = [self.default_hw_device.key]
        for key, var in self.device_check_vars.items():
            var.set(key in valid_keys)
        self.combo_yolo_model.set(cfg.yolo_model or "自動")

        self.selected_target_classes = list(cfg.target_classes)
        self._update_classes_summary_label()

        self.chk_debug_var.set(bool(cfg.debug_mode))
        self._debug_enabled = bool(cfg.debug_mode)

        self.text_prompt.delete("1.0", "end")
        self.text_prompt.insert("1.0", cfg.prompt_text or DEFAULT_AI_PROMPT)

        self._set_entry(self.entry_lm_url, cfg.lm_url)
        self.combo_lm_model.set(cfg.lm_model)
        self._set_entry(self.entry_vlm_batch, str(cfg.vlm_batch_size))
        self._set_entry(self.entry_vlm_queue_max, str(cfg.vlm_queue_max_size))
        self._set_entry(self.entry_max_img_size, str(cfg.max_img_size))
        self._set_entry(self.entry_max_tokens, str(cfg.max_tokens))
        self._set_entry(self.entry_vlm_timeout, str(cfg.vlm_timeout_sec))
        self.chk_disable_thinking_var.set(bool(cfg.disable_thinking))

        self.chk_ignore_static_var.set(bool(cfg.ignore_static_objects))
        self.chk_protect_person_var.set(bool(cfg.protect_static_person))
        self._set_entry(self.entry_min_move, str(cfg.min_move_dist_px))
        self.chk_adaptive_var.set(bool(cfg.use_adaptive_threshold))
        self.chk_save_person_normal_var.set(bool(cfg.save_person_on_normal))

        self._set_entry(self.entry_base_conf, f"{cfg.base_yolo_conf:.2f}")
        self._set_entry(self.entry_min_area, str(cfg.min_area_ratio))
        self._set_entry(self.entry_imgsz, str(cfg.yolo_imgsz))
        if cfg.openvino_precision in OPENVINO_PRECISION_OPTIONS:
            self.combo_ov_precision.set(cfg.openvino_precision)
        else:
            self.combo_ov_precision.set(OPENVINO_PRECISION_OPTIONS[0])

        self._set_entry(self.entry_normal_int, str(cfg.normal_interval_sec))
        self._set_entry(self.entry_high_int, str(cfg.high_interval_sec))
        self._set_entry(self.entry_track_dur, str(cfg.tracking_duration_sec))
        self._set_entry(self.entry_collect_int, str(cfg.min_collect_interval_sec))
        self._set_entry(self.entry_event_gap, str(cfg.event_gap_flush_sec))

    @staticmethod
    def _set_entry(entry: ctk.CTkEntry, value: str) -> None:
        prev_state = str(entry.cget("state"))
        if prev_state == "disabled":
            entry.configure(state="normal")
        entry.delete(0, "end")
        if value:
            entry.insert(0, value)
        if prev_state == "disabled":
            entry.configure(state="disabled")

    @staticmethod
    def _parse_float(entry: ctk.CTkEntry, default: float) -> float:
        try:
            return float(entry.get().strip())
        except ValueError:
            return default

    @staticmethod
    def _parse_int(entry: ctk.CTkEntry, default: int) -> int:
        try:
            return int(float(entry.get().strip()))
        except ValueError:
            return default

    def _collect_config_from_ui(self) -> AppConfig:
        """メインスレッド上で全UI項目を安全な AppConfig スナップショットへ集約する。"""
        selected_keys = [
            dev.key
            for dev in self.hw_devices
            if self.device_check_vars.get(dev.key) and self.device_check_vars[dev.key].get()
        ]
        primary_label = (
            self.hw_by_key[selected_keys[0]].label
            if selected_keys
            else self.default_hw_device.label
        )
        cfg = AppConfig(
            video_dir=self.entry_video_dir.get().strip(),
            save_dir=self.entry_save_dir.get().strip(),
            device_label=primary_label,
            selected_device_keys=selected_keys,
            yolo_model=self.combo_yolo_model.get().strip(),
            openvino_precision=self.combo_ov_precision.get().strip(),
            yolo_imgsz=self._parse_int(self.entry_imgsz, 640),
            target_classes=list(self.selected_target_classes),
            base_yolo_conf=self._parse_float(self.entry_base_conf, 0.50),
            min_area_ratio=self._parse_float(self.entry_min_area, 0.005),
            use_adaptive_threshold=bool(self.chk_adaptive_var.get()),
            ignore_static_objects=bool(self.chk_ignore_static_var.get()),
            protect_static_person=bool(self.chk_protect_person_var.get()),
            min_move_dist_px=self._parse_float(self.entry_min_move, 15.0),
            normal_interval_sec=self._parse_float(self.entry_normal_int, 0.5),
            high_interval_sec=self._parse_float(self.entry_high_int, 0.2),
            tracking_duration_sec=self._parse_float(self.entry_track_dur, 5.0),
            min_collect_interval_sec=self._parse_float(self.entry_collect_int, 1.0),
            event_gap_flush_sec=self._parse_float(self.entry_event_gap, 30.0),
            lm_url=self.entry_lm_url.get().strip(),
            lm_model=self.combo_lm_model.get().strip(),
            vlm_batch_size=self._parse_int(self.entry_vlm_batch, 10),
            vlm_queue_max_size=self._parse_int(self.entry_vlm_queue_max, 50),
            max_img_size=self._parse_int(self.entry_max_img_size, 800),
            max_tokens=self._parse_int(self.entry_max_tokens, 1024),
            vlm_timeout_sec=self._parse_int(self.entry_vlm_timeout, 180),
            disable_thinking=bool(self.chk_disable_thinking_var.get()),
            prompt_text=self.text_prompt.get("1.0", "end").strip() or DEFAULT_AI_PROMPT,
            save_person_on_normal=bool(self.chk_save_person_normal_var.get()),
            debug_mode=bool(self.chk_debug_var.get()),
        )
        return cfg.sanitized()

    def _sync_live_config_if_running(self) -> None:
        """解析実行中なら UI の最新詳細設定をパイプラインへ即時反映する（サイレント）。"""
        if not self._is_running or self._pipeline is None:
            return
        cfg = self._collect_config_from_ui()
        changed = self._pipeline.update_live_config(cfg)
        if changed:
            save_config(cfg, self.config_path)

    def _apply_live_settings_now(self) -> None:
        """「🔄 実行中の解析へ即時反映」ボタン押下時。"""
        if not self._is_running or self._pipeline is None:
            return
        cfg = self._collect_config_from_ui()
        changed = self._pipeline.update_live_config(cfg)
        save_config(cfg, self.config_path)
        if not changed:
            self.log("ℹ️ [実行中設定反映] 変更された項目はありませんでした（すべて適用済みです）。")

    # --------------------------------------------------
    # ログ出力（完全スレッドセーフ＋長時間稼働ローテーション）
    # --------------------------------------------------
    def _clear_log(self) -> None:
        self.text_log.delete("1.0", "end")
        self._gui_log_line_count = 0

    def _write_debug_file(self, line: str) -> None:
        if not self._debug_enabled:
            return
        with self._file_log_lock:
            try:
                with open(self.debug_log_path, "a", encoding="utf-8") as f:
                    f.write(f"{line}\n")
            except Exception:
                pass

    def debug_log(self, msg: str) -> None:
        if self._debug_enabled:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            self._write_debug_file(f"[{ts}] [DEBUG] {msg}")

    def log(self, message: str) -> None:
        ts_short = time.strftime("%H:%M:%S")
        line_count = message.count("\n") + 1

        def _append() -> None:
            if self._is_closing:
                return
            try:
                self.text_log.insert("end", f"[{ts_short}] {message}\n")
                self._gui_log_line_count += line_count
                if self._gui_log_line_count > MAX_GUI_LOG_LINES + 300:
                    self.text_log.delete("1.0", "301.0")
                    self._gui_log_line_count -= 300
                self.text_log.see("end")
            except Exception:
                pass

        if not self._is_closing:
            try:
                self.after(0, _append)
            except Exception:
                pass

        if self._debug_enabled:
            ts_full = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            self._write_debug_file(f"[{ts_full}] [INFO] {message}")

    def _log_startup_diagnostics(self) -> None:
        dev_names = ", ".join(d.label for d in self.hw_devices if d.available)
        self.log(f"✅ ハードウェア検出完了: {dev_names}")
        self.log(
            f"🖥️ 推奨デバイス: {self.default_hw_device.label} ({self.default_hw_device.detail})"
        )
        for note in self.hw_notes:
            self.log(f"ℹ️ {note}")

    # --------------------------------------------------
    # イベントハンドラ
    # --------------------------------------------------
    def _on_debug_toggle(self) -> None:
        self._debug_enabled = bool(self.chk_debug_var.get())
        if self._debug_enabled:
            self.log(f"🐞 デバッグログ出力 ON -> {self.debug_log_path}")
        else:
            self.log("🐞 デバッグログ出力 OFF")
        self._sync_live_config_if_running()

    def _browse_video_dir(self) -> None:
        initial = self.entry_video_dir.get().strip() or str(Path.home())
        path = filedialog.askdirectory(initialdir=initial if os.path.isdir(initial) else None)
        if path:
            self._set_entry(self.entry_video_dir, path)

    def _browse_save_dir(self) -> None:
        initial = self.entry_save_dir.get().strip() or str(Path.home())
        path = filedialog.askdirectory(initialdir=initial if os.path.isdir(initial) else None)
        if path:
            self._set_entry(self.entry_save_dir, path)

    def _open_save_dir(self) -> None:
        save_dir = self.entry_save_dir.get().strip()
        if not save_dir or not os.path.isdir(save_dir):
            messagebox.showinfo("フォルダ未作成", "有効な保存フォルダが指定されていません。")
            return
        open_folder_in_explorer(save_dir)

    def _browse_yolo_model(self) -> None:
        path = filedialog.askopenfilename(
            title="カスタム YOLO モデル (.pt) を選択",
            filetypes=[("PyTorch YOLO Model", "*.pt"), ("All Files", "*.*")],
        )
        if path:
            self.combo_yolo_model.set(path)

    def _open_class_dialog(self) -> None:
        def _on_apply(new_classes: List[str]) -> None:
            self.selected_target_classes = list(new_classes)
            self._update_classes_summary_label()
            label = ", ".join(new_classes) if new_classes else "全クラス対象"
            self.log(f"🎯 検出対象クラスを更新 ({len(new_classes)}個): {label}")
            self._sync_live_config_if_running()

        ClassSelectionWindow(self, self.selected_target_classes, _on_apply)

    def _update_classes_summary_label(self) -> None:
        if not self.selected_target_classes:
            self.lbl_classes_summary.configure(text="選択中: 全クラス対象 (フィルタなし)")
            return
        head = ", ".join(self.selected_target_classes[:4])
        extra = (
            f" (+{len(self.selected_target_classes) - 4}個)"
            if len(self.selected_target_classes) > 4
            else ""
        )
        self.lbl_classes_summary.configure(text=f"選択中: {head}{extra}")

    def _reset_prompt_text(self) -> None:
        self.text_prompt.delete("1.0", "end")
        self.text_prompt.insert("1.0", DEFAULT_AI_PROMPT)
        self.log("ℹ️ AI解析プロンプトを既定値に戻しました。")
        self._sync_live_config_if_running()

    def _on_save_config_clicked(self) -> None:
        cfg = self._collect_config_from_ui()
        if save_config(cfg, self.config_path):
            self.log(f"💾 設定を保存しました: {self.config_path}")
            self._sync_live_config_if_running()
        else:
            self.log("⚠️ 設定の保存に失敗しました。")

    def _on_reset_config_clicked(self) -> None:
        if self._is_running:
            return
        if not messagebox.askyesno(
            "設定リセット", "詳細設定を初期値に戻しますか？（フォルダ設定は保持されます）"
        ):
            return
        cur = self._collect_config_from_ui()
        fresh = AppConfig(video_dir=cur.video_dir, save_dir=cur.save_dir)
        self._apply_config_to_widgets(fresh)
        self.log("↩ 設定を初期値へリセットしました。")

    def _on_fetch_lm_models(self) -> None:
        url = self.entry_lm_url.get().strip()
        self.log(f"LM Studio からモデル一覧を取得中: {url}")

        def _worker() -> None:
            vlm_ids, all_ids, err = fetch_lm_models(url)
            if err:
                self.log(f"❌ モデル一覧取得失敗: {err}")
                return
            if not all_ids:
                self.log("⚠️ LM Studio にロード中のモデルが見つかりませんでした。")
                return
            candidates = vlm_ids if vlm_ids else all_ids
            selected = candidates[0]

            def _update_ui() -> None:
                if self._is_closing:
                    return
                self.combo_lm_model.configure(values=candidates)
                self.combo_lm_model.set(selected)
                self._sync_live_config_if_running()

            self.after(0, _update_ui)
            skipped = len(all_ids) - len(vlm_ids)
            extra = f"（埋め込みモデル {skipped} 件を自動除外）" if skipped > 0 else ""
            self.log(f"✅ モデル取得成功: {selected} {extra} / 候補: {', '.join(candidates)}")

        threading.Thread(target=_worker, daemon=True).start()

    def _on_test_lm(self) -> None:
        url = self.entry_lm_url.get().strip()
        model_id = self.combo_lm_model.get().strip()
        disable_thinking = bool(self.chk_disable_thinking_var.get())
        self.log(f"LM Studio 接続テストを開始: {url} (モデル: {model_id})")

        def _worker() -> None:
            ok, msg, _ = test_lm_connection(
                url, model_id, timeout=30.0, disable_thinking=disable_thinking
            )
            self.log(f"{'✅' if ok else '❌'} {msg}")

        threading.Thread(target=_worker, daemon=True).start()

    # --------------------------------------------------
    # AI 自動最適設定（ベンチマーク実測 -> 選択モーダル）
    # --------------------------------------------------
    def _on_auto_config(self) -> None:
        if self._is_running or self._is_auto_tuning or not self._hw_ready:
            return

        cfg = self._collect_config_from_ui()
        self._is_auto_tuning = True
        self.btn_auto_config.configure(state="disabled")
        self.btn_start.configure(state="disabled")
        self.progress_bar.set(0.05)
        self.lbl_progress.configure(text="🤖 AI自動最適設定: 実測ベンチマークを開始しています...")
        self.log("🤖 実動画サンプリング＋ベンチマークによる AI自動最適設定を開始します...")

        def _on_bench_status(text: str, ratio: float) -> None:
            if self._is_closing:
                return
            self.after(
                0,
                lambda t=text, r=ratio: (not self._is_closing)
                and (
                    self.lbl_progress.configure(text=f"🤖 自動設定: {t}"),
                    self.progress_bar.set(r),
                ),
            )

        def _worker() -> None:
            try:
                report = run_benchmark_and_auto_tune(
                    current_cfg=cfg,
                    hw_devices=self.hw_devices,
                    default_hw=self.default_hw_device,
                    on_log=self.log,
                    on_status=_on_bench_status,
                )

                def _open_result_modal() -> None:
                    self._is_auto_tuning = False
                    if self._is_closing:
                        return
                    self.btn_auto_config.configure(state="normal")
                    self.btn_start.configure(state="normal")
                    b = report.benchmark
                    yolo_s = (
                        f"{b.yolo_bench_fps:.1f} fps ({b.yolo_bench_ms:.1f} ms/枚)"
                        if b.yolo_bench_fps
                        else "-- fps"
                    )
                    vlm_s = (
                        f"{b.vlm_bench_sec_per_frame:.2f} 秒/枚"
                        if b.vlm_bench_sec_per_frame
                        else "-- 秒/枚"
                    )
                    self.lbl_speed_metrics.configure(
                        text=f"⚡ ベンチ結果 YOLO: {yolo_s}  |  🤖 AI判定: {vlm_s}"
                    )
                    self.lbl_progress.configure(
                        text="🤖 自動最適設定の計測完了 — 適用する項目を選択してください"
                    )
                    AutoTuneResultWindow(self, report, self._apply_auto_tune_selection)

                self.after(0, _open_result_modal)
            except Exception as exc:
                self.log(f"❌ AI自動最適設定エラー: {exc}")

                def _recover() -> None:
                    self._is_auto_tuning = False
                    if self._is_closing:
                        return
                    self.btn_auto_config.configure(state="normal")
                    self.btn_start.configure(state="normal")
                    self.lbl_progress.configure(text="待機中...")
                    self.progress_bar.set(0.0)

                self.after(0, _recover)

        threading.Thread(target=_worker, name="AutoTuneWorker", daemon=True).start()

    def _apply_auto_tune_selection(
        self, updates: Dict[str, Any], applied_items: List[AutoTuneItem]
    ) -> None:
        if not updates:
            self.log("ℹ️ AI自動最適設定: 選択項目が 0 件のため変更は適用されませんでした。")
            self.lbl_progress.configure(text="待機中...")
            return

        current_cfg = self._collect_config_from_ui()
        merged_dict = asdict(current_cfg)
        for key, val in updates.items():
            if key in merged_dict:
                merged_dict[key] = val

        new_cfg = AppConfig(**merged_dict).sanitized()
        self._apply_config_to_widgets(new_cfg)
        save_config(new_cfg, self.config_path)

        changed_summaries = [
            f"{it.label}: {_format_setting_value(it.current_value)} → {_format_setting_value(it.recommended_value)}"
            for it in applied_items
            if it.changed
        ]
        if changed_summaries:
            self.log(
                f"✨ [AI自動最適設定] {len(applied_items)} 項目を適用しました "
                f"(うち値変更 {len(changed_summaries)} 項目):\n  ・"
                + "\n  ・".join(changed_summaries)
            )
        else:
            self.log(
                f"✨ [AI自動最適設定] {len(applied_items)} 項目を適用しました（すでに最適値と一致していました）。"
            )
        self.lbl_progress.configure(text="待機中...（自動最適設定を反映済み）")

    # --------------------------------------------------
    # 解析開始・一時停止/再開・停止
    # --------------------------------------------------
    def _start_analysis(self) -> None:
        if self._is_running or self._is_auto_tuning or not self._hw_ready:
            return

        cfg = self._collect_config_from_ui()
        ok, err_msg = cfg.validate_for_run()
        if not ok:
            messagebox.showerror("入力エラー", err_msg)
            self.log(f"❌ 開始不可: {err_msg}")
            return

        selected_devices = [
            self.hw_by_key[k] for k in cfg.selected_device_keys if k in self.hw_by_key
        ]
        if not selected_devices:
            selected_devices = [self.default_hw_device]
            cfg.selected_device_keys = [self.default_hw_device.key]
            self.device_check_vars[self.default_hw_device.key].set(True)
            self.log(
                f"ℹ️ 推論デバイス未選択のため既定の {self.default_hw_device.label} を選択しました。"
            )

        save_config(cfg, self.config_path)

        self._is_running = True
        self.btn_start.configure(state="disabled")
        self.btn_pause.configure(
            state="normal", text="⏸ 一時停止", fg_color="#D97706", hover_color="#B45309"
        )
        self.btn_stop.configure(state="normal")
        self._set_running_lock_state(True)

        self.progress_bar.set(0.0)
        self.lbl_progress.configure(text="解析パイプラインを初期化中...")
        self.lbl_speed_metrics.configure(
            text="⚡ YOLO: 計測中...  |  🤖 AI判定: 待機中 (-- 秒/枚)"
        )
        self.lbl_queue_metrics.configure(
            text=f"📦 待機キュー: 0/{cfg.vlm_queue_max_size}  |  異常: 0  |  保存: 0",
            text_color="#CBD5E1",
        )

        self._pipeline = AnalysisPipeline(
            config=cfg,
            hw_devices=selected_devices,
            on_log=self.log,
            on_debug=self.debug_log,
            on_progress=self._on_pipeline_progress,
            on_finish=self._on_pipeline_finish,
            on_image_saved=self._on_pipeline_image_saved,
        )
        self._analysis_thread = threading.Thread(
            target=self._pipeline.run, name="AnalysisMain", daemon=True
        )
        self._analysis_thread.start()

    def _toggle_pause_analysis(self) -> None:
        if not self._is_running or self._pipeline is None:
            return
        if self._pipeline.is_paused:
            self._pipeline.resume()
            self.btn_pause.configure(
                text="⏸ 一時停止", fg_color="#D97706", hover_color="#B45309"
            )
        else:
            self._pipeline.pause()
            self.btn_pause.configure(
                text="▶ 再開", fg_color="#0284C7", hover_color="#0369A1"
            )

    def _stop_analysis(self) -> None:
        if self._is_running and self._pipeline is not None:
            self._pipeline.request_stop()
            self.btn_stop.configure(state="disabled")
            self.btn_pause.configure(state="disabled")
            self.log("⏹️ 停止要求を送信しました。現在の処理を安全に中断しています...")

    def _on_pipeline_image_saved(self, saved_path: Path) -> None:
        """プレビュータブが表示中のときだけ新着画像を通知する（非表示時は完全スルー）。"""
        if self._is_closing:
            return
        self.after(
            0,
            lambda p=saved_path: (not self._is_closing) and self.preview_widget.notify_new_image(p),
        )

    def _on_pipeline_progress(self, snap: ProgressSnapshot) -> None:
        """最新スナップショットへ集約し、GUI イベントキューの滞留を防止する。"""
        self._pending_progress = snap
        if self._is_closing or self._progress_flush_scheduled:
            return
        self._progress_flush_scheduled = True
        try:
            self.after(0, self._flush_pipeline_progress)
        except Exception:
            self._progress_flush_scheduled = False

    def _flush_pipeline_progress(self) -> None:
        self._progress_flush_scheduled = False
        snap = self._pending_progress
        if self._is_closing or snap is None:
            return
        pct = snap.ratio * 100.0
        eta = f" | {snap.eta_text}" if snap.eta_text else ""
        fname = f" | {snap.current_video_label}" if snap.current_video_label else ""
        pause_prefix = "⏸ " if snap.is_paused else ""
        self.lbl_progress.configure(
            text=f"{pause_prefix}[{snap.completed_videos}/{snap.total_videos}件 {pct:.1f}%] {snap.phase_text}{fname}{eta}"
        )
        self.progress_bar.set(snap.ratio)

        if snap.yolo_fps_ma is not None and snap.yolo_ms_ma is not None:
            if len(snap.per_device_fps) >= 2:
                breakdown = " + ".join(
                    f"{tag}:{fps:.0f}" for tag, fps in snap.per_device_fps.items()
                )
                yolo_str = f"並列合計 {snap.yolo_fps_ma:.1f} fps [{breakdown}]"
            else:
                yolo_str = f"{snap.yolo_fps_ma:.1f} fps ({snap.yolo_ms_ma:.1f}ms/枚)"
        else:
            yolo_str = "-- fps (-- ms/枚)"

        if snap.vlm_sec_per_frame_ma is not None:
            last_detail = (
                f" (直近{snap.vlm_last_batch_frames}枚:{snap.vlm_last_batch_sec:.1f}s)"
                if snap.vlm_last_batch_sec is not None and snap.vlm_last_batch_frames > 0
                else ""
            )
            vlm_str = f"{snap.vlm_sec_per_frame_ma:.2f} 秒/枚{last_detail}"
        else:
            vlm_str = "待機中 (-- 秒/枚)"

        self.lbl_speed_metrics.configure(
            text=f"⚡ YOLO: {yolo_str}  |  🤖 AI判定: {vlm_str}"
        )
        queue_color = "#FCA5A5" if snap.abnormal_events > 0 else "#CBD5E1"
        self.lbl_queue_metrics.configure(
            text=(
                f"📦 待機キュー: {snap.vlm_queue_pending}/{snap.vlm_queue_max}  |  "
                f"異常: {snap.abnormal_events}  |  保存: {snap.saved_images}"
            ),
            text_color=queue_color,
        )

    def _on_pipeline_finish(self, stats: PipelineStats, stopped: bool) -> None:
        def _reset() -> None:
            self._is_running = False
            if self._is_closing:
                return
            self.btn_start.configure(state="normal")
            self.btn_pause.configure(
                state="disabled", text="⏸ 一時停止", fg_color="#D97706", hover_color="#B45309"
            )
            self.btn_stop.configure(state="disabled")
            self._set_running_lock_state(False)

            elapsed = (
                stats.active_elapsed_sec
                if stats.active_elapsed_sec > 0
                else (
                    max(0.01, time.perf_counter() - stats.started_at)
                    if stats.started_at
                    else 0.0
                )
            )
            overall_fps = (
                (stats.scanned_frames / elapsed)
                if elapsed > 0 and stats.scanned_frames > 0
                else 0.0
            )
            avg_vlm = (
                f"{stats.vlm_total_sec / stats.vlm_frames_evaluated:.2f} 秒/枚 ({stats.vlm_frames_evaluated}枚)"
                if stats.vlm_frames_evaluated > 0
                else "送信なし"
            )
            self.lbl_speed_metrics.configure(
                text=(
                    f"📊 最終平均 スキャン: {overall_fps:.1f} fps ({stats.scanned_frames}枚)  |  "
                    f"🤖 AI判定平均: {avg_vlm}"
                )
            )
            self.lbl_queue_metrics.configure(
                text=f"📦 待機キュー: 0  |  異常: {stats.abnormal_events}  |  保存: {stats.saved_images}",
                text_color="#FCA5A5" if stats.abnormal_events > 0 else "#CBD5E1",
            )

            if stopped:
                self.lbl_progress.configure(
                    text=f"停止済み ({stats.completed_videos}/{stats.total_videos}件 | 保存画像: {stats.saved_images}枚)"
                )
            else:
                self.progress_bar.set(1.0)
                self.lbl_progress.configure(
                    text=f"完了 ({stats.completed_videos}/{stats.total_videos}件 | 異常: {stats.abnormal_events}件 | 保存: {stats.saved_images}枚)"
                )

        if not self._is_closing:
            try:
                self.after(0, _reset)
            except Exception:
                pass

    # --------------------------------------------------
    # リソース監視 & 終了処理
    # --------------------------------------------------
    def _start_vram_poller(self) -> None:
        """GUIスレッドを止めないようバックグラウンドで VRAM 使用量を定期取得する。"""

        def _poll() -> None:
            first = get_nvidia_vram_usage()
            if first is None:
                self._cached_vram_text = "N/A"
                return
            while not self._is_closing:
                usage = get_nvidia_vram_usage()
                if usage is not None:
                    used_mb, total_mb = usage
                    self._cached_vram_text = f"{used_mb}/{total_mb} MB"
                for _ in range(50):
                    if self._is_closing:
                        return
                    time.sleep(0.1)

        threading.Thread(target=_poll, name="VramPoller", daemon=True).start()

    def _schedule_resource_monitor(self) -> None:
        if self._is_closing:
            return
        try:
            cpu = psutil.cpu_percent()
            ram = psutil.virtual_memory()
            ram_used_gb = ram.used / (1024**3)
            ram_total_gb = ram.total / (1024**3)
            text = (
                f"CPU: {cpu:4.1f}% | RAM: {ram.percent:4.1f}% "
                f"({ram_used_gb:.1f}/{ram_total_gb:.1f} GB) | VRAM: {self._cached_vram_text}"
            )
            self.status_bar.configure(text=text)
        except Exception:
            pass
        self.after(1500, self._schedule_resource_monitor)

    def _on_close_window(self) -> None:
        if self._is_running:
            if not messagebox.askyesno(
                "終了確認", "現在解析を実行中です。安全に停止して終了しますか？"
            ):
                return
            if self._pipeline is not None:
                self._pipeline.request_stop()
        self.preview_widget.deactivate()
        if self._hw_ready:
            try:
                save_config(self._collect_config_from_ui(), self.config_path)
            except Exception:
                pass
        self._is_closing = True
        self.destroy()


def run_gui() -> None:
    app = SurveillanceAIMonitorApp()
    app.mainloop()
