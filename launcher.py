"""超軽量 Windows 11 ランチャー EXE エントリポイント（オンデマンド Python / OpenVINO / CUDA 12.8 自動導入）。

PyInstaller で本ファイルのみをビルドすることで、配布サイズを約 15MB (ZIP) に抑えつつ、
Python 未導入の Windows 11 PC でもダブルクリック 1 回で必要なバックエンドだけ自動導入・起動できます。
"""

from __future__ import annotations

import argparse
import ctypes
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import messagebox, ttk
import traceback
from typing import List, Optional

# surveillance_monitor.runtime_manager は標準ライブラリのみ使用（重パッケージ非依存）
from surveillance_monitor.runtime_manager import (
    BackendStatus,
    execute_backend_action,
    get_backend_status,
    get_runtime_root,
    get_venv_dir,
    get_venv_python,
    setup_core_runtime,
    wait_for_pid_exit,
)

APP_VERSION = "2.0.1"
BG_DARK = "#0F172A"
BG_CARD = "#1E293B"
FG_TEXT = "#F1F5F9"
FG_MUTED = "#94A3B8"
ACCENT_BLUE = "#0284C7"
ACCENT_GREEN = "#16A34A"
UI_FONT = ("Yu Gothic UI", 10)
TITLE_FONT = ("Yu Gothic UI", 13, "bold")
MONO_FONT = ("Consolas", 9)


def _get_launcher_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _resolve_app_entry_script(explicit: str = "") -> Optional[Path]:
    """本体アプリ (yolo_ai_monitor_gui.py) の場所を探索する。"""
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
    base = _get_launcher_base_dir()
    for candidate in (
        base / "app" / "yolo_ai_monitor_gui.py",
        base / "yolo_ai_monitor_gui.py",
    ):
        if candidate.is_file():
            return candidate
    return None


def _show_fatal_dialog(msg: str) -> None:
    try:
        log_path = get_runtime_root() / "launcher_crash.log"
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n{msg}\n")
    except Exception:
        pass
    if os.name == "nt":
        try:
            ctypes.windll.user32.MessageBoxW(
                0, msg, "Surveillance AI Monitor - 起動エラー", 0x10
            )
            return
        except Exception:
            pass
    print(msg, file=sys.stderr)


def _launch_main_app(
    venv_dir: Path, entry_script: Path, passthrough_args: List[str]
) -> int:
    """構築済み venv から本体アプリを起動する（GUI は即離脱、--cli は終了コード伝播）。"""
    is_cli = "--cli" in passthrough_args or "--help" in passthrough_args or "-h" in passthrough_args
    py_exe = get_venv_python(venv_dir, windowed=(not is_cli))
    if not py_exe.is_file():
        py_exe = get_venv_python(venv_dir, windowed=False)

    env = os.environ.copy()
    if getattr(sys, "frozen", False):
        env["SURVEILLANCE_LAUNCHER_EXE"] = str(Path(sys.executable).resolve())
    else:
        env["SURVEILLANCE_LAUNCHER_PY"] = str(Path(__file__).resolve())
    env["SURVEILLANCE_DATA_DIR"] = str(get_runtime_root())

    cmd = [str(py_exe), str(entry_script)] + passthrough_args
    if is_cli:
        return subprocess.call(cmd, cwd=str(entry_script.parent), env=env)

    subprocess.Popen(cmd, cwd=str(entry_script.parent), env=env, close_fds=True)
    return 0


class _DarkBaseWindow(tk.Tk):
    """標準 tkinter + ttk だけで見やすく構築した超軽量ダークテーマウィンドウ。"""

    def __init__(self, title: str, width: int = 640, height: int = 470) -> None:
        super().__init__()
        self.title(title)
        self.configure(bg=BG_DARK)
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        x = max(20, (sw - width) // 2)
        y = max(20, (sh - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.minsize(560, 420)

        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Blue.Horizontal.TProgressbar",
            troughcolor="#1E293B",
            background="#38BDF8",
            bordercolor="#334155",
            lightcolor="#38BDF8",
            darkcolor="#0284C7",
            thickness=14,
        )


class FirstTimeSetupWizard(_DarkBaseWindow):
    """初回起動時のオンデマンドセットアップウィザード。"""

    def __init__(
        self,
        venv_dir: Path,
        entry_script: Path,
        status: BackendStatus,
        passthrough_args: List[str],
    ) -> None:
        super().__init__(
            f"Surveillance AI Monitor v{APP_VERSION} - 初回セットアップ", 680, 540
        )
        self.venv_dir = venv_dir
        self.entry_script = entry_script
        self.status = status
        self.passthrough_args = passthrough_args
        self.cancel_event = threading.Event()
        self._running = False
        self.installed_ok = False

        self.var_openvino = tk.BooleanVar(value=True)
        self.var_cuda = tk.BooleanVar(value=False)

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        pad = tk.Frame(self, bg=BG_DARK)
        pad.pack(fill="both", expand=True, padx=18, pady=14)

        tk.Label(
            pad,
            text=f"🚀 防犯カメラ AI 異常検知システム v{APP_VERSION}",
            bg=BG_DARK,
            fg="#38BDF8",
            font=TITLE_FONT,
            anchor="w",
        ).pack(fill="x")

        tk.Label(
            pad,
            text=(
                "初回起動のため、この PC 専用の実行環境を自動セットアップします。\n"
                "OpenVINO や NVIDIA CUDA (13 / 12.8 自動判定) は後からアプリ画面上でいつでも追加・切替できます。"
            ),
            bg=BG_DARK,
            fg=FG_MUTED,
            font=("Yu Gothic UI", 9),
            justify="left",
            anchor="w",
        ).pack(fill="x", pady=(4, 10))

        # PC 検出情報カード
        hw_card = tk.Frame(pad, bg=BG_CARD, highlightbackground="#334155", highlightthickness=1)
        hw_card.pack(fill="x", pady=(0, 10))
        rec_cu = self.status.recommended_cuda
        if self.status.nvidia_gpu_name:
            drv_s = f" / Driver {self.status.nvidia_driver_version}" if self.status.nvidia_driver_version else ""
            cc_s = f" / CC {self.status.nvidia_compute_cap}" if self.status.nvidia_compute_cap else ""
            nv_txt = f"{self.status.nvidia_gpu_name} (VRAM {self.status.nvidia_vram_mb} MB{drv_s}{cc_s})"
        else:
            nv_txt = "未検出（Intel NPU / iGPU / CPU で動作します）"
        tk.Label(
            hw_card,
            text=f"CPU: {self.status.cpu_brand}\nNVIDIA GPU: {nv_txt}\n導入先: {self.venv_dir}",
            bg=BG_CARD,
            fg=FG_TEXT,
            font=MONO_FONT,
            justify="left",
            anchor="w",
            padx=12,
            pady=8,
        ).pack(fill="x")

        # コンポーネント選択カード
        opt_card = tk.Frame(pad, bg=BG_CARD, highlightbackground="#334155", highlightthickness=1)
        opt_card.pack(fill="x", pady=(0, 10))
        tk.Label(
            opt_card,
            text="📦 導入するコンポーネント（必要なものだけ選択）",
            bg=BG_CARD,
            fg="#93C5FD",
            font=("Yu Gothic UI", 10, "bold"),
            anchor="w",
            padx=12,
        ).pack(fill="x", pady=(8, 4))

        var_core = tk.BooleanVar(value=True)
        tk.Checkbutton(
            opt_card,
            text="基本ランタイム [必須] — Python 3.12 + YOLO26 + OpenCV + GUI + 軽量CPU版PyTorch (約 350 MB)",
            variable=var_core,
            state="disabled",
            bg=BG_CARD,
            fg=FG_TEXT,
            disabledforeground="#CBD5E1",
            selectcolor="#0F172A",
            activebackground=BG_CARD,
            font=("Yu Gothic UI", 9),
            anchor="w",
            padx=14,
        ).pack(fill="x", pady=2)

        self.chk_ov = tk.Checkbutton(
            opt_card,
            text="OpenVINO 高速化 [推奨] — Intel NPU / Intel iGPU / 全CPU を高速化 (約 250 MB / 後から追加可)",
            variable=self.var_openvino,
            bg=BG_CARD,
            fg=FG_TEXT,
            selectcolor="#0F172A",
            activebackground=BG_CARD,
            activeforeground=FG_TEXT,
            font=("Yu Gothic UI", 9),
            anchor="w",
            padx=14,
        )
        self.chk_ov.pack(fill="x", pady=2)

        cuda_state = "normal" if self.status.nvidia_gpu_name else "disabled"
        cuda_text = (
            f"NVIDIA {rec_cu.label} [自動判定: {rec_cu.tag}] — {self.status.nvidia_gpu_name} で GPU 高速化 (約 2.8 GB / 後から追加可)"
            if self.status.nvidia_gpu_name
            else "NVIDIA CUDA (13 / 12.8 自動判定) — NVIDIA GPU 未検出のため不要"
        )
        self.chk_cuda = tk.Checkbutton(
            opt_card,
            text=cuda_text,
            variable=self.var_cuda,
            state=cuda_state,
            bg=BG_CARD,
            fg=FG_TEXT,
            disabledforeground="#64748B",
            selectcolor="#0F172A",
            activebackground=BG_CARD,
            activeforeground=FG_TEXT,
            font=("Yu Gothic UI", 9),
            anchor="w",
            padx=14,
        )
        self.chk_cuda.pack(fill="x", pady=(2, 8))

        # 進捗バー & ログ
        self.lbl_status = tk.Label(
            pad,
            text="「インストールして起動」を押すと自動セットアップを開始します。",
            bg=BG_DARK,
            fg="#7DD3FC",
            font=("Yu Gothic UI", 9, "bold"),
            anchor="w",
        )
        self.lbl_status.pack(fill="x", pady=(2, 4))

        self.pbar = ttk.Progressbar(
            pad, style="Blue.Horizontal.TProgressbar", maximum=100, value=0
        )
        self.pbar.pack(fill="x", pady=(0, 8))

        log_wrap = tk.Frame(pad, bg="#020617")
        log_wrap.pack(fill="both", expand=True, pady=(0, 10))
        self.txt_log = tk.Text(
            log_wrap,
            bg="#020617",
            fg="#CBD5E1",
            font=MONO_FONT,
            height=9,
            relief="flat",
            wrap="word",
        )
        scroll = tk.Scrollbar(log_wrap, command=self.txt_log.yview)
        self.txt_log.configure(yscrollcommand=scroll.set, state="disabled")
        scroll.pack(side="right", fill="y")
        self.txt_log.pack(side="left", fill="both", expand=True, padx=6, pady=6)

        # ボタン行
        btn_row = tk.Frame(pad, bg=BG_DARK)
        btn_row.pack(fill="x")
        self.btn_cancel = tk.Button(
            btn_row,
            text="キャンセル / 終了",
            bg="#475569",
            fg="#FFFFFF",
            activebackground="#334155",
            activeforeground="#FFFFFF",
            relief="flat",
            font=UI_FONT,
            padx=14,
            pady=7,
            command=self._on_cancel,
        )
        self.btn_cancel.pack(side="left")

        self.btn_install = tk.Button(
            btn_row,
            text="⬇ インストールして起動",
            bg=ACCENT_GREEN,
            fg="#FFFFFF",
            activebackground="#15803D",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Yu Gothic UI", 10, "bold"),
            padx=20,
            pady=7,
            command=self._start_install,
        )
        self.btn_install.pack(side="right")

    def _append_log(self, msg: str) -> None:
        def _do() -> None:
            self.txt_log.configure(state="normal")
            self.txt_log.insert("end", msg + "\n")
            self.txt_log.see("end")
            self.txt_log.configure(state="disabled")

        try:
            self.after(0, _do)
        except Exception:
            pass

    def _set_progress(self, ratio: float, text: str) -> None:
        def _do() -> None:
            self.pbar["value"] = max(0, min(100, int(ratio * 100)))
            self.lbl_status.configure(text=text)

        try:
            self.after(0, _do)
        except Exception:
            pass

    def _start_install(self) -> None:
        if self._running:
            return
        self._running = True
        self.cancel_event.clear()
        self.btn_install.configure(state="disabled", bg="#334155")
        self.chk_ov.configure(state="disabled")
        self.chk_cuda.configure(state="disabled")
        self.btn_cancel.configure(text="中断する")

        want_ov = bool(self.var_openvino.get())
        want_cuda = bool(self.var_cuda.get())

        def _worker() -> None:
            ok, msg = setup_core_runtime(
                venv_dir=self.venv_dir,
                install_openvino=want_ov,
                install_cuda=want_cuda,
                on_log=self._append_log,
                on_progress=self._set_progress,
                cancel_event=self.cancel_event,
            )

            def _finish() -> None:
                self._running = False
                if ok:
                    self.installed_ok = True
                    self.lbl_status.configure(text="✅ 完了！アプリ本体を起動しています...")
                    self.after(400, self.destroy)
                else:
                    self.lbl_status.configure(text=f"❌ {msg}")
                    self.btn_install.configure(state="normal", bg=ACCENT_GREEN, text="🔄 再試行")
                    self.chk_ov.configure(state="normal")
                    if self.status.nvidia_gpu_name:
                        self.chk_cuda.configure(state="normal")
                    self.btn_cancel.configure(text="終了")

            self.after(0, _finish)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_cancel(self) -> None:
        if self._running:
            self.cancel_event.set()
            self._append_log("⏹️ キャンセル要求を送信しました...")
            self.btn_cancel.configure(state="disabled")
        else:
            self.destroy()

    def _on_close(self) -> None:
        if self._running:
            if not messagebox.askyesno("確認", "セットアップを中断して終了しますか？"):
                return
            self.cancel_event.set()
        self.destroy()


class BackendUpdaterWindow(_DarkBaseWindow):
    """本体アプリ終了後に Windows DLL ロック無しでバックエンド更新＋自動再起動を行うウィンドウ。"""

    def __init__(
        self,
        action: str,
        wait_pid: int,
        venv_dir: Path,
        entry_script: Optional[Path],
    ) -> None:
        super().__init__(
            f"Surveillance AI Monitor - 推論バックエンド更新", 620, 380
        )
        self.action = action
        self.wait_pid = wait_pid
        self.venv_dir = venv_dir
        self.entry_script = entry_script
        self.cancel_event = threading.Event()
        self.updated_ok = False

        pad = tk.Frame(self, bg=BG_DARK)
        pad.pack(fill="both", expand=True, padx=16, pady=14)

        rec_cu_label = get_backend_status(venv_dir=venv_dir).recommended_cuda.label
        action_titles = {
            "install_cuda": f"⚡ NVIDIA {rec_cu_label} ランタイムを導入しています (約 2.8 GB)",
            "switch_torch_cpu": "↩ 軽量 CPU 版 PyTorch へ切り替えています (約 180 MB)",
            "install_openvino": "⚡ OpenVINO ランタイムを導入しています (約 250 MB)",
            "remove_openvino": "🗑 OpenVINO ランタイムを削除しています",
        }
        tk.Label(
            pad,
            text=action_titles.get(action, f"バックエンド更新中 ({action})"),
            bg=BG_DARK,
            fg="#38BDF8",
            font=TITLE_FONT,
            anchor="w",
        ).pack(fill="x", pady=(0, 6))

        self.lbl_status = tk.Label(
            pad,
            text="本体アプリの安全な終了を待機しています...",
            bg=BG_DARK,
            fg=FG_TEXT,
            font=UI_FONT,
            anchor="w",
        )
        self.lbl_status.pack(fill="x", pady=(0, 4))

        self.pbar = ttk.Progressbar(
            pad, style="Blue.Horizontal.TProgressbar", maximum=100, value=5
        )
        self.pbar.pack(fill="x", pady=(0, 8))

        self.txt_log = tk.Text(
            pad,
            bg="#020617",
            fg="#CBD5E1",
            font=MONO_FONT,
            height=12,
            relief="flat",
            wrap="word",
            state="disabled",
        )
        self.txt_log.pack(fill="both", expand=True, pady=(0, 8))

        self.btn_close = tk.Button(
            pad,
            text="中断する",
            bg="#475569",
            fg="#FFFFFF",
            relief="flat",
            font=UI_FONT,
            padx=14,
            pady=6,
            command=self._on_cancel,
        )
        self.btn_close.pack(side="right")
        self.after(100, self._begin)

    def _log(self, msg: str) -> None:
        def _do() -> None:
            self.txt_log.configure(state="normal")
            self.txt_log.insert("end", msg + "\n")
            self.txt_log.see("end")
            self.txt_log.configure(state="disabled")

        try:
            self.after(0, _do)
        except Exception:
            pass

    def _prog(self, ratio: float, text: str) -> None:
        def _do() -> None:
            self.pbar["value"] = max(0, min(100, int(ratio * 100)))
            self.lbl_status.configure(text=text)

        try:
            self.after(0, _do)
        except Exception:
            pass

    def _begin(self) -> None:
        def _worker() -> None:
            if self.wait_pid > 0:
                self._log(f"⏳ 起動中プロセス (PID={self.wait_pid}) の終了を待機しています...")
                wait_for_pid_exit(self.wait_pid, timeout_sec=20.0)
            py_exe = get_venv_python(self.venv_dir, windowed=False)
            ok, msg, _ = execute_backend_action(
                action=self.action,
                python_exe=py_exe,
                on_log=self._log,
                on_progress=self._prog,
                cancel_event=self.cancel_event,
            )

            def _done() -> None:
                if ok:
                    self.updated_ok = True
                    self.lbl_status.configure(text=f"✅ {msg} アプリを再起動します...")
                    self.after(600, self.destroy)
                else:
                    self.lbl_status.configure(text=f"❌ {msg}")
                    self.btn_close.configure(text="閉じる", state="normal")

            self.after(0, _done)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_cancel(self) -> None:
        if not self.updated_ok:
            self.cancel_event.set()
        self.destroy()


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--setup", action="store_true")
    parser.add_argument("--upgrade-backend", default="")
    parser.add_argument("--wait-pid", type=int, default=0)
    parser.add_argument("--relaunch", default="")
    known, passthrough = parser.parse_known_args()

    entry_script = _resolve_app_entry_script(known.relaunch)
    if entry_script is None:
        _show_fatal_dialog(
            "アプリ本体 (app\\yolo_ai_monitor_gui.py) が見つかりませんでした。\n"
            "配布フォルダ全体（SurveillanceAIMonitor フォルダごと）を展開した状態で起動してください。"
        )
        return 1

    venv_dir = get_venv_dir(entry_script.parent)

    # モード 1: 本体アプリ終了後の安全なバックエンド更新（CUDA 12.8 切替等）
    if known.upgrade_backend:
        win = BackendUpdaterWindow(
            action=known.upgrade_backend,
            wait_pid=known.wait_pid,
            venv_dir=venv_dir,
            entry_script=entry_script,
        )
        win.mainloop()
        if win.updated_ok:
            return _launch_main_app(venv_dir, entry_script, [])
        return 1

    # --help が渡されて未セットアップの場合は簡潔案内
    status = get_backend_status(venv_dir=venv_dir)
    if not status.venv_ready or known.setup:
        if "--help" in passthrough or "-h" in passthrough:
            print("Surveillance AI Monitor Launcher v" + APP_VERSION)
            print("初回起動時に必要な Python ランタイムおよび推論バックエンドを自動導入します。")
            return 0
        wizard = FirstTimeSetupWizard(
            venv_dir=venv_dir,
            entry_script=entry_script,
            status=status,
            passthrough_args=passthrough,
        )
        wizard.mainloop()
        if not wizard.installed_ok:
            return 0

    return _launch_main_app(venv_dir, entry_script, passthrough)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException as exc:
        _show_fatal_dialog(f"予期しないランチャーエラー: {exc}\n\n{traceback.format_exc()}")
        sys.exit(1)
