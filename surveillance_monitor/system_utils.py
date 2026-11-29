"""Windows 11 互換・ハードウェア検出・安全I/Oユーティリティ。"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import importlib
import importlib.metadata
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from .constants import REQUIRED_PACKAGES


class _SafeNullStream:
    """PyInstaller --windowed 実行時に stdout/stderr が None の場合に代替する安全なストリーム。"""

    encoding = "utf-8"
    errors = "replace"

    def write(self, data: str) -> int:
        return len(data) if data else 0

    def writelines(self, lines) -> None:
        return None

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False

    def reconfigure(self, **_kwargs) -> None:
        return None

    def fileno(self) -> int:
        raise OSError("SafeNullStream has no fileno")


def ensure_stdio_for_windowed_exe() -> None:
    """PyInstaller --windowed 実行時に sys.stdout / sys.stderr が None になる問題を安全に回避する。"""
    if sys.stdout is None:
        sys.stdout = _SafeNullStream()  # type: ignore[assignment]
    if sys.stderr is None:
        sys.stderr = _SafeNullStream()  # type: ignore[assignment]


def report_fatal_startup_error(exc: BaseException, trace_text: str) -> Path:
    """EXE 起動時などに未捕捉例外が発生した際、クラッシュログ保存とエラーダイアログ表示を行う。"""
    log_path = get_writable_data_dir() / "startup_crash.log"
    try:
        from datetime import datetime

        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n[{stamp}] FATAL ERROR: {exc}\n{trace_text}\n")
    except Exception:
        pass

    if os.name == "nt":
        try:
            msg = (
                "起動時または実行中に予期しないエラーが発生しました。\n\n"
                f"エラー内容: {exc}\n\n"
                f"詳細ログ保存先:\n{log_path}\n\n"
                "※EXE 配布版をご利用の場合は、.exe 単体ではなく\n"
                "  SurveillanceAIMonitor フォルダごと配置して起動してください。"
            )
            ctypes.windll.user32.MessageBoxW(
                0, msg, "Surveillance AI Monitor - 起動エラー", 0x10
            )
        except Exception:
            pass
    return log_path


def get_app_base_dir() -> Path:
    """スクリプトまたは PyInstaller EXE の基準ディレクトリを返す。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_writable_data_dir() -> Path:
    """設定・モデルキャッシュ・デバッグログ用の書き込み可能ディレクトリを返す。"""
    candidate = get_app_base_dir()
    try:
        probe = candidate / ".app_write_test.tmp"
        probe.write_bytes(b"1")
        probe.unlink(missing_ok=True)
        return candidate
    except Exception:
        local_app_data = os.environ.get("LOCALAPPDATA") or str(Path.home())
        fallback = Path(local_app_data) / "SurveillanceAIMonitor"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def subprocess_no_window_kwargs() -> dict:
    """Windows で子プロセス起動時の黒窓（コンソール）出現を抑止する kwargs。"""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


class PreventSleep:
    """解析中に Windows の自動スリープを抑止するコンテキストマネージャー。"""

    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001

    def __enter__(self) -> "PreventSleep":
        if os.name == "nt":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(
                    self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED
                )
            except Exception:
                pass
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if os.name == "nt":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS)
            except Exception:
                pass


def save_image_safe(save_path: str | Path, frame: np.ndarray, quality: int = 90) -> bool:
    """Windows の日本語（非ASCII）パスでも確実に保存できる JPEG/PNG 書き出し。"""
    path = Path(save_path)
    ext = path.suffix.lower() or ".jpg"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)] if ext in (".jpg", ".jpeg") else []
    ok, encoded = cv2.imencode(ext, frame, params)
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())
    return True


def open_folder_in_explorer(folder_path: str | Path) -> bool:
    """指定フォルダを OS のファイルマネージャー（Windows Explorer 等）で開く。"""
    path_str = str(folder_path)
    if not os.path.isdir(path_str):
        return False
    try:
        if os.name == "nt":
            os.startfile(path_str)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path_str])
        else:
            subprocess.Popen(["xdg-open", path_str])
        return True
    except Exception:
        return False


def get_cpu_brand_name() -> str:
    """CPU ブランド名を取得する。"""
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if val:
                    return str(val).strip()
        except Exception:
            pass
    return platform.processor() or "CPU"


@dataclass
class HardwareDevice:
    """検出された推論デバイス情報。"""

    key: str  # "cuda", "ov_gpu", "ov_npu", "ov_cpu", "torch_cpu"
    label: str  # GUI表示ラベル
    backend: str  # "pytorch" or "openvino"
    device_arg: str  # Ultralytics predict() の device 引数 ("cuda:0", "intel:gpu", "intel:npu", "intel:cpu", "cpu")
    available: bool
    detail: str = ""


def detect_hardware_devices() -> Tuple[List[HardwareDevice], HardwareDevice, List[str]]:
    """
    実行PCで利用可能な推論デバイスを正確に検出する。

    Returns:
        (全検出リスト, 推奨デフォルトデバイス, 診断メッセージ一覧)
    """
    devices: List[HardwareDevice] = []
    notes: List[str] = []
    cpu_brand = get_cpu_brand_name()

    # 1. NVIDIA CUDA (PyTorch) の実動作チェック
    cuda_ready = False
    nvidia_gpu_name = ""
    nvidia_vram_mb = 0
    try:
        import torch

        if torch.cuda.is_available():
            nvidia_gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            nvidia_vram_mb = int(props.total_memory // (1024 * 1024))
            # sm_120 (RTX 50系) 等のカーネル互換性を実際に1要素テンソル演算で検証
            try:
                t = torch.zeros(1, device="cuda:0")
                _ = (t + 1).item()
                cuda_ready = True
                devices.append(
                    HardwareDevice(
                        key="cuda",
                        label=f"NVIDIA dGPU ({nvidia_gpu_name})",
                        backend="pytorch",
                        device_arg="cuda:0",
                        available=True,
                        detail=f"CUDA {torch.version.cuda} / VRAM {nvidia_vram_mb} MB",
                    )
                )
            except Exception as kernel_err:
                notes.append(
                    f"NVIDIA GPU ({nvidia_gpu_name}) を検出しましたが、PyTorch CUDA カーネルが非互換です: {kernel_err}"
                )
    except Exception as exc:
        notes.append(f"PyTorch CUDA 検出エラー: {exc}")

    # nvidia-smi で GPU 自体が存在するか補助確認（CPU版PyTorch導入時の案内用）
    if not cuda_ready:
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
                **subprocess_no_window_kwargs(),
            )
            if res.returncode == 0 and res.stdout.strip():
                line = res.stdout.strip().splitlines()[0]
                notes.append(
                    f"NVIDIA GPU ({line}) が搭載されていますが CUDA版 PyTorch が有効ではありません（CUDAを使う場合は cu128 等のPyTorchを導入してください）。"
                )
        except Exception:
            pass

    # 2. OpenVINO (Intel iGPU / Intel NPU / 汎用 x86-64 CPU)
    ov_available = False
    ov_devs: List[str] = []
    try:
        import openvino as ov

        core = ov.Core()
        ov_devs = [str(d).upper() for d in core.available_devices]
        ov_available = True

        # GPU (Intel iGPU / Arc) — 複数 GPU がある場合は Intel GPU を優先表示
        gpu_devs = [d for d in ov_devs if d.startswith("GPU")]
        if gpu_devs:
            selected_ov_gpu = gpu_devs[0]
            gpu_full = "Intel iGPU"
            for gd in gpu_devs:
                try:
                    name = str(core.get_property(gd, "FULL_DEVICE_NAME"))
                except Exception:
                    name = gd
                if "INTEL" in name.upper() or "IGPU" in name.upper():
                    selected_ov_gpu = gd
                    gpu_full = name
                    break
                if gd == gpu_devs[0]:
                    gpu_full = name
            devices.append(
                HardwareDevice(
                    key="ov_gpu",
                    label="Intel iGPU (OpenVINO)",
                    backend="openvino",
                    device_arg="xpu",
                    available=True,
                    detail=f"{gpu_full} ({selected_ov_gpu})",
                )
            )

        # NPU (Intel Core Ultra NPU)
        if any(d.startswith("NPU") for d in ov_devs):
            try:
                npu_full = core.get_property("NPU", "FULL_DEVICE_NAME")
            except Exception:
                npu_full = "Intel NPU"
            devices.append(
                HardwareDevice(
                    key="ov_npu",
                    label="Intel NPU (OpenVINO)",
                    backend="openvino",
                    device_arg="npu",
                    available=True,
                    detail=str(npu_full),
                )
            )

        # CPU (OpenVINO) — Intel / AMD どちらの x86-64 CPU でも高速動作
        if any(d.startswith("CPU") for d in ov_devs):
            devices.append(
                HardwareDevice(
                    key="ov_cpu",
                    label="CPU (OpenVINO 高速化)",
                    backend="openvino",
                    device_arg="cpu",
                    available=True,
                    detail=cpu_brand,
                )
            )
    except Exception as exc:
        notes.append(f"OpenVINO 初期化スキップ: {exc}")

    # 3. PyTorch CPU (常に利用可能な最終フォールバック)
    devices.append(
        HardwareDevice(
            key="torch_cpu",
            label="CPU (PyTorch 汎用)",
            backend="pytorch",
            device_arg="cpu",
            available=True,
            detail=cpu_brand,
        )
    )

    # 推奨デフォルト選定：
    # - VRAM 10GB以上の大型dGPU: NVIDIA CUDA を推奨
    # - VRAM 8GB以下のdGPU環境で Intel NPU / iGPU がある場合:
    #   LM Studio が dGPU VRAM を大きく使用するため、YOLO は Intel NPU (> iGPU) を推奨し VRAM 競合を回避
    by_key = {d.key: d for d in devices}
    if "cuda" in by_key and nvidia_vram_mb >= 10000:
        default_dev = by_key["cuda"]
    elif "ov_npu" in by_key:
        default_dev = by_key["ov_npu"]
        if "cuda" in by_key and 0 < nvidia_vram_mb < 10000:
            notes.append(
                f"dGPU VRAM ({nvidia_vram_mb}MB) を LM Studio に専念させるため、YOLO 既定デバイスを Intel NPU (OpenVINO) に設定しました（iGPU / NVIDIA dGPU への切替も可能です）。"
            )
    elif "ov_gpu" in by_key:
        default_dev = by_key["ov_gpu"]
        if "cuda" in by_key and 0 < nvidia_vram_mb < 10000:
            notes.append(
                f"dGPU VRAM ({nvidia_vram_mb}MB) を LM Studio に優先確保するため、YOLO 既定デバイスを Intel iGPU (OpenVINO) に設定しました（NVIDIA dGPU への切替も可能です）。"
            )
    elif "cuda" in by_key:
        default_dev = by_key["cuda"]
    elif "ov_cpu" in by_key:
        default_dev = by_key["ov_cpu"]
    else:
        default_dev = by_key["torch_cpu"]

    if not ov_available:
        notes.append("OpenVINO が利用不可のため、PyTorch バックエンドを使用します。")

    return devices, default_dev, notes


def check_required_packages() -> List[Dict[str, str]]:
    """必須ライブラリのインストール状態とバージョンを診断する。"""
    report = []
    for module_name, pip_name in REQUIRED_PACKAGES.items():
        status = "OK"
        version = "-"
        try:
            mod = importlib.import_module(module_name)
            try:
                version = importlib.metadata.version(pip_name)
            except Exception:
                version = str(getattr(mod, "__version__", "installed"))
        except Exception as exc:
            status = f"未導入 ({exc.__class__.__name__})"
        report.append(
            {
                "module": module_name,
                "package": pip_name,
                "status": status,
                "version": version,
            }
        )
    return report


def get_nvidia_vram_usage() -> Optional[Tuple[int, int]]:
    """NVIDIA GPU の VRAM 使用量 (used_mb, total_mb) を返す（利用不可なら None）。"""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
            **subprocess_no_window_kwargs(),
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = res.stdout.strip().splitlines()[0].split(",")
            return int(parts[0].strip()), int(parts[1].strip())
    except Exception:
        pass
    return None
