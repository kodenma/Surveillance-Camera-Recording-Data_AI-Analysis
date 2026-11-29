"""オンデマンド推論バックエンド管理（Python / Core / OpenVINO / NVIDIA CUDA 12.8 の自動DL・導入・切替）。

このモジュールは Python 標準ライブラリのみに依存するため、
超軽量ランチャー EXE (launcher.py) と本体アプリ (gui.py) の両方から安全にインポートできます。
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata
import io
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Callable, List, Optional, Sequence, Tuple
import urllib.request
import zipfile

# 公式スタンドアロンパッケージマネージャ uv (MIT/Apache-2.0, 約14MB ZIP)
UV_DOWNLOAD_URL = (
    "https://github.com/astral-sh/uv/releases/latest/download/"
    "uv-x86_64-pc-windows-msvc.zip"
)
PYTORCH_CUDA132_INDEX = "https://download.pytorch.org/whl/cu132"
PYTORCH_CUDA130_INDEX = "https://download.pytorch.org/whl/cu130"
PYTORCH_CUDA128_INDEX = "https://download.pytorch.org/whl/cu128"
PYTORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"

# Pascal / Maxwell 等（Compute Capability < 7.5: CUDA 13 非対応）の名前フォールバック判定
_RE_PRE_TURING_GPU = re.compile(
    r"\b(GTX\s*(?:10\d\d|9\d\d|8\d\d|7\d\d)|GT\s*10\d\d|TITAN\s*X(?:p)?|MX[1-4]\d\d|QUADRO\s*[PMK]\d{3,4}|TESLA\s*[PK]\d+)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CudaPlan:
    """実行 PC の GPU 世代・ドライバから自動選択された PyTorch CUDA 導入プラン。"""

    tag: str        # "cu132" | "cu130" | "cu128"
    label: str      # "CUDA 13.2" | "CUDA 13.0" | "CUDA 12.8"
    index_url: str
    reason: str


@dataclass(frozen=True)
class NvidiaGpuInfo:
    """nvidia-smi から軽量取得した NVIDIA GPU 詳細情報。"""

    name: str
    vram_mb: int
    driver_version: Optional[str] = None
    compute_cap: Optional[str] = None

# 基本ランタイム（約350MB: CPU版PyTorch + YOLO + OpenCV + CustomTkinter）
CORE_BASE_PACKAGES = [
    "customtkinter>=5.2.0",
    "opencv-python>=4.8.0",
    "ultralytics>=8.4.0",
    "psutil>=5.9.0",
    "requests>=2.31.0",
    "numpy>=1.24.0",
    "pillow>=10.0.0",
]
OPENVINO_PACKAGE_SPEC = "openvino>=2025.0.0"

# venv が正常に揃っているか判定する必須ディストリビューション名
_CORE_REQUIRED_DISTS = (
    "customtkinter",
    "opencv-python",
    "ultralytics",
    "torch",
    "psutil",
    "requests",
    "pillow",
)


def _no_window_kwargs() -> dict:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def get_runtime_root() -> Path:
    """ランタイム venv・ツール (uv.exe) を配置する短い書き込み可能ルートディレクトリ。"""
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA") or str(Path.home())
        root = Path(local_app) / "SurveillanceAIMonitor"
    else:
        root = Path.home() / ".surveillance_ai_monitor"
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_venv_dir(app_dir: Optional[Path] = None) -> Path:
    """使用する Python 仮想環境パスを返す（ローカル .venv があれば優先、無ければ %LOCALAPPDATA%）。"""
    if app_dir is not None:
        local_venv = app_dir / ".venv"
        if (local_venv / "Scripts" / "python.exe").is_file():
            return local_venv
    return get_runtime_root() / "venv"


def get_venv_python(venv_dir: Optional[Path] = None, windowed: bool = False) -> Path:
    vdir = venv_dir or get_venv_dir()
    if os.name == "nt":
        exe_name = "pythonw.exe" if windowed else "python.exe"
        return vdir / "Scripts" / exe_name
    return vdir / "bin" / "python"


def get_uv_exe_path() -> Path:
    name = "uv.exe" if os.name == "nt" else "uv"
    return get_runtime_root() / "tools" / name


def detect_cpu_brand_fast() -> str:
    """外部ライブラリを使わずに CPU ブランド名を取得する。"""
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


def detect_nvidia_gpu_info() -> Optional[NvidiaGpuInfo]:
    """nvidia-smi で NVIDIA GPU 名・総 VRAM・ドライバ版・Compute Capability を軽量検出する。"""
    # 1. compute_cap 含む完全クエリ（新しいドライバ向け）
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=4,
            **_no_window_kwargs(),
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4 and parts[0]:
                vram_mb = int(float(parts[1])) if parts[1] else 0
                drv = parts[2] if parts[2] and parts[2].upper() != "N/A" else None
                cc = parts[3] if parts[3] and parts[3].upper() != "N/A" else None
                return NvidiaGpuInfo(
                    name=parts[0],
                    vram_mb=vram_mb,
                    driver_version=drv,
                    compute_cap=cc,
                )
    except Exception:
        pass

    # 2. 旧ドライバ向けフォールバック（compute_cap 列無し）
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=4,
            **_no_window_kwargs(),
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            if parts and parts[0]:
                vram_mb = int(float(parts[1])) if len(parts) > 1 and parts[1] else 0
                drv = parts[2] if len(parts) > 2 and parts[2] else None
                return NvidiaGpuInfo(name=parts[0], vram_mb=vram_mb, driver_version=drv)
    except Exception:
        pass
    return None


def detect_nvidia_gpu_via_smi() -> Optional[Tuple[str, int]]:
    """nvidia-smi で NVIDIA GPU 名と総 VRAM(MB) を軽量検出する（後方互換ラッパー）。"""
    info = detect_nvidia_gpu_info()
    if info is None:
        return None
    return info.name, info.vram_mb


def select_optimal_cuda_plan(
    gpu_name: Optional[str] = None,
    driver_version: Optional[str] = None,
    compute_cap: Optional[str] = None,
) -> CudaPlan:
    """
    NVIDIA ドライバ版および GPU 世代 (Compute Capability) から最適な PyTorch CUDA 版を自動判定する。

    - Turing 以降 (CC >= 7.5) かつ Driver >= 595 -> CUDA 13.2 (cu132)
    - Turing 以降 (CC >= 7.5) かつ Driver >= 580 -> CUDA 13.0 (cu130)
    - Pascal/GTX 10 系 (CC < 7.5) または Driver < 580 -> CUDA 12.8 (cu128)
    """
    drv_num: Optional[float] = None
    if driver_version:
        m = re.match(r"^\s*(\d+(?:\.\d+)?)", str(driver_version))
        if m:
            try:
                drv_num = float(m.group(1))
            except ValueError:
                drv_num = None

    cc_num: Optional[float] = None
    if compute_cap:
        m_cc = re.match(r"^\s*(\d+(?:\.\d+)?)", str(compute_cap))
        if m_cc:
            try:
                cc_num = float(m_cc.group(1))
            except ValueError:
                cc_num = None

    # Pascal / Maxwell (CUDA 13 非対応) 判定
    is_pre_turing = False
    if cc_num is not None:
        is_pre_turing = cc_num < 7.5
    elif gpu_name and _RE_PRE_TURING_GPU.search(gpu_name):
        is_pre_turing = True

    if is_pre_turing:
        cc_note = f"CC {cc_num:.1f}" if cc_num is not None else (gpu_name or "旧世代GPU")
        return CudaPlan(
            tag="cu128",
            label="CUDA 12.8",
            index_url=PYTORCH_CUDA128_INDEX,
            reason=f"旧世代 GPU ({cc_note} / Pascal 等は CUDA 13 非対応) のため互換性の高い CUDA 12.8 を自動選択",
        )

    if drv_num is not None and drv_num >= 595.0:
        cc_txt = f" / CC {cc_num:.1f}" if cc_num is not None else ""
        return CudaPlan(
            tag="cu132",
            label="CUDA 13.2",
            index_url=PYTORCH_CUDA132_INDEX,
            reason=f"Driver {driver_version}{cc_txt} が CUDA 13.2 対応のため最新最適化版 (cu132) を自動選択",
        )

    if drv_num is not None and drv_num >= 580.0:
        cc_txt = f" / CC {cc_num:.1f}" if cc_num is not None else ""
        return CudaPlan(
            tag="cu130",
            label="CUDA 13.0",
            index_url=PYTORCH_CUDA130_INDEX,
            reason=f"Driver {driver_version}{cc_txt} が CUDA 13.0 対応のため CUDA 13.0 (cu130) を自動選択",
        )

    drv_txt = f"Driver {driver_version} (580 未満)" if driver_version else "ドライバ版不明"
    return CudaPlan(
        tag="cu128",
        label="CUDA 12.8",
        index_url=PYTORCH_CUDA128_INDEX,
        reason=f"{drv_txt} のため広範な環境で安定動作する CUDA 12.8 (cu128) を自動選択",
    )


def _cuda_install_fallback_plans(primary: CudaPlan) -> List[CudaPlan]:
    """選択プランから安全フォールバック順 (例: cu132 -> cu130 -> cu128) を構築する。"""
    all_plans = {
        "cu132": CudaPlan("cu132", "CUDA 13.2", PYTORCH_CUDA132_INDEX, "CUDA 13.2"),
        "cu130": CudaPlan("cu130", "CUDA 13.0", PYTORCH_CUDA130_INDEX, "CUDA 13.0 フォールバック"),
        "cu128": CudaPlan("cu128", "CUDA 12.8", PYTORCH_CUDA128_INDEX, "CUDA 12.8 フォールバック"),
    }
    order = {
        "cu132": ["cu132", "cu130", "cu128"],
        "cu130": ["cu130", "cu128"],
        "cu128": ["cu128"],
    }.get(primary.tag, ["cu128"])
    result = [primary]
    for tag in order[1:]:
        result.append(all_plans[tag])
    return result


def _read_dist_version_from_site_packages(
    site_packages: Path, dist_name: str
) -> Optional[str]:
    """外部 venv の site-packages から *.dist-info を直接読み高速にバージョン取得する。"""
    if not site_packages.is_dir():
        return None
    target_norm = dist_name.lower().replace("-", "_")
    try:
        for entry in site_packages.iterdir():
            if not entry.is_dir() or not entry.name.endswith(".dist-info"):
                continue
            stem = entry.name[: -len(".dist-info")]
            if "-" not in stem:
                continue
            pkg_part, ver_part = stem.rsplit("-", 1)
            if pkg_part.lower().replace("-", "_") == target_norm:
                return ver_part
    except OSError:
        return None
    return None


def get_installed_pkg_version(
    dist_name: str, venv_dir: Optional[Path] = None
) -> Optional[str]:
    """指定パッケージの導入バージョンを返す（未導入なら None）。heavy import なし。"""
    if venv_dir is not None:
        sp = (
            venv_dir / "Lib" / "site-packages"
            if os.name == "nt"
            else venv_dir / "lib"
        )
        return _read_dist_version_from_site_packages(sp, dist_name)
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


@dataclass
class BackendStatus:
    """現在のランタイムおよびオンデマンド推論バックエンド導入状況。"""

    venv_dir: Path
    venv_ready: bool
    missing_core_packages: List[str]
    torch_version: Optional[str]
    cuda_installed: bool
    openvino_version: Optional[str]
    openvino_installed: bool
    nvidia_gpu_name: Optional[str]
    nvidia_vram_mb: int
    cpu_brand: str
    torch_loaded_in_process: bool
    nvidia_driver_version: Optional[str] = None
    nvidia_compute_cap: Optional[str] = None
    recommended_cuda: CudaPlan = CudaPlan(
        "cu128", "CUDA 12.8", PYTORCH_CUDA128_INDEX, "標準 CUDA 12.8"
    )


def get_backend_status(venv_dir: Optional[Path] = None) -> BackendStatus:
    """現在プロセスまたは指定 venv のバックエンド導入状況を高速診断する。"""
    check_external = venv_dir is not None
    target_venv = venv_dir if venv_dir is not None else Path(sys.prefix)
    py_exe = get_venv_python(target_venv, windowed=False)

    missing: List[str] = []
    if check_external and not py_exe.is_file():
        missing = list(_CORE_REQUIRED_DISTS)
    else:
        for dist in _CORE_REQUIRED_DISTS:
            if get_installed_pkg_version(dist, venv_dir=venv_dir) is None:
                missing.append(dist)

    torch_ver = get_installed_pkg_version("torch", venv_dir=venv_dir)
    ov_ver = get_installed_pkg_version("openvino", venv_dir=venv_dir)
    cuda_ok = bool(torch_ver and "+cu" in torch_ver.lower())

    nv_info = detect_nvidia_gpu_info()
    nv_name = nv_info.name if nv_info else None
    nv_vram = nv_info.vram_mb if nv_info else 0
    nv_drv = nv_info.driver_version if nv_info else None
    nv_cc = nv_info.compute_cap if nv_info else None
    cuda_plan = select_optimal_cuda_plan(nv_name, nv_drv, nv_cc)

    return BackendStatus(
        venv_dir=target_venv,
        venv_ready=(len(missing) == 0),
        missing_core_packages=missing,
        torch_version=torch_ver,
        cuda_installed=cuda_ok,
        openvino_version=ov_ver,
        openvino_installed=(ov_ver is not None),
        nvidia_gpu_name=nv_name,
        nvidia_vram_mb=nv_vram,
        cpu_brand=detect_cpu_brand_fast(),
        torch_loaded_in_process=("torch" in sys.modules),
        nvidia_driver_version=nv_drv,
        nvidia_compute_cap=nv_cc,
        recommended_cuda=cuda_plan,
    )


def find_system_python312() -> Optional[List[str]]:
    """uv が利用不可な環境向けに、導入済み Python 3.10-3.12 コマンドを探索する。"""
    candidates: List[List[str]] = []
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        for ver in ("Python312", "Python311", "Python310"):
            p = Path(local_app) / "Programs" / "Python" / ver / "python.exe"
            if p.is_file():
                candidates.append([str(p)])
        candidates.extend([["py", "-3.12"], ["py", "-3.11"], ["py", "-3.10"], ["python"]])
    else:
        candidates.extend([["python3.12"], ["python3.11"], ["python3"]])

    for cmd in candidates:
        try:
            res = subprocess.run(
                cmd + ["-c", "import sys; print(sys.version_info[:2])"],
                capture_output=True,
                text=True,
                timeout=5,
                **_no_window_kwargs(),
            )
            if res.returncode == 0 and any(
                tag in res.stdout for tag in ("(3, 12)", "(3, 11)", "(3, 10)")
            ):
                return cmd
        except Exception:
            continue
    return None


def ensure_uv_available(
    on_log: Callable[[str], None],
    on_progress: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Optional[Path]:
    """高速パッケージマネージャ uv.exe を検出または自動ダウンロードする。"""
    existing_in_path = shutil.which("uv")
    if existing_in_path:
        return Path(existing_in_path)

    local_uv = get_uv_exe_path()
    if local_uv.is_file():
        return local_uv

    if os.name != "nt":
        return None

    local_uv.parent.mkdir(parents=True, exist_ok=True)
    on_log("📥 高速インストーラー (uv) をダウンロード中 (約14MB)...")
    if on_progress:
        on_progress(0.05, "インストーラー (uv) をダウンロード中...")

    try:
        req = urllib.request.Request(
            UV_DOWNLOAD_URL,
            headers={"User-Agent": "SurveillanceAIMonitor/2.0"},
        )
        buf = io.BytesIO()
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    on_log("⏹️ ダウンロードをキャンセルしました。")
                    return None
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                buf.write(chunk)
                downloaded += len(chunk)
                if on_progress and total > 0:
                    pct = downloaded / float(total)
                    on_progress(
                        0.05 + pct * 0.12,
                        f"インストーラー (uv) ダウンロード中... {downloaded / 1048576:.1f}/{total / 1048576:.1f} MB",
                    )

        buf.seek(0)
        with zipfile.ZipFile(buf) as zf:
            uv_member = next(
                (m for m in zf.namelist() if m.lower().endswith("uv.exe")), None
            )
            if not uv_member:
                raise RuntimeError("uv.exe がアーカイブ内に見つかりませんでした。")
            tmp_target = local_uv.with_suffix(".exe.tmp")
            tmp_target.write_bytes(zf.read(uv_member))
            tmp_target.replace(local_uv)

        on_log(f"✅ インストーラー (uv) の準備が完了しました: {local_uv}")
        return local_uv
    except Exception as exc:
        on_log(f"⚠️ uv の取得をスキップし、標準 Python/pip へフォールバックします: {exc}")
        return None


def _run_streaming_cmd(
    cmd: Sequence[str],
    on_log: Callable[[str], None],
    cancel_event: Optional[threading.Event] = None,
    env: Optional[dict] = None,
) -> int:
    """サブプロセスを実行し、標準出力/エラーを行単位でリアルタイム通知する。"""
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    run_env.setdefault("PYTHONIOENCODING", "utf-8")
    run_env.setdefault("UV_NO_PROGRESS", "1")
    run_env.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")

    proc = subprocess.Popen(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=run_env,
        **_no_window_kwargs(),
    )
    assert proc.stdout is not None
    try:
        for raw_line in proc.stdout:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                return -1
            line = raw_line.strip()
            if line:
                on_log(line)
        return proc.wait()
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass


def setup_core_runtime(
    venv_dir: Path,
    install_openvino: bool,
    install_cuda: bool,
    on_log: Callable[[str], None],
    on_progress: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[bool, str]:
    """
    Python 3.12 仮想環境と基本ランタイム（＋選択された OpenVINO / CUDA 12.8）を構築する。
    Python 未導入の Windows 11 PC でも uv がポータブル Python 3.12 を自動取得して完結する。
    """
    emit = on_progress or (lambda _r, _t: None)
    uv_exe = ensure_uv_available(on_log, emit, cancel_event)
    if cancel_event is not None and cancel_event.is_set():
        return False, "ユーザーによりキャンセルされました。"

    py_exe = get_venv_python(venv_dir, windowed=False)

    # 1. venv 作成（Python 3.12 未導入なら uv が自動ダウンロード）
    if not py_exe.is_file():
        emit(0.20, "Python 3.12 実行環境を構築中...")
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        if uv_exe is not None:
            on_log(f"🐍 Python 3.12 環境を構築しています: {venv_dir}")
            rc = _run_streaming_cmd(
                [str(uv_exe), "venv", "--python", "3.12", "--seed", str(venv_dir)],
                on_log,
                cancel_event,
            )
            if rc != 0:
                return False, f"仮想環境の作成に失敗しました (exit={rc})。"
        else:
            sys_py = find_system_python312()
            if not sys_py:
                return (
                    False,
                    "Python 3.10〜3.12 および uv の取得に失敗しました。"
                    "インターネット接続をご確認の上、再試行してください。",
                )
            on_log(f"🐍 システム Python ({' '.join(sys_py)}) で仮想環境を作成中...")
            rc = _run_streaming_cmd(
                sys_py + ["-m", "venv", str(venv_dir)], on_log, cancel_event
            )
            if rc != 0:
                return False, f"venv 作成に失敗しました (exit={rc})。"

    if cancel_event is not None and cancel_event.is_set():
        return False, "ユーザーによりキャンセルされました。"

    def _pip_install(args: List[str]) -> int:
        if uv_exe is not None:
            return _run_streaming_cmd(
                [str(uv_exe), "pip", "install", "--python", str(py_exe)] + args,
                on_log,
                cancel_event,
            )
        return _run_streaming_cmd(
            [str(py_exe), "-m", "pip", "install"] + args, on_log, cancel_event
        )

    # 2. PyTorch 導入（CUDA 13 / 12.8 自動判定 または 軽量 CPU 版）
    if install_cuda:
        nv_info = detect_nvidia_gpu_info()
        primary_plan = select_optimal_cuda_plan(
            nv_info.name if nv_info else None,
            nv_info.driver_version if nv_info else None,
            nv_info.compute_cap if nv_info else None,
        )
        on_log(f"🧭 CUDA 自動判定: {primary_plan.label} ({primary_plan.reason})")
        rc = -1
        for plan in _cuda_install_fallback_plans(primary_plan):
            emit(0.32, f"PyTorch {plan.label} ({plan.tag}) をダウンロード＆導入中 (約 2.8 GB)...")
            on_log(f"⚡ PyTorch ({plan.label} / {plan.tag}) をインストール中... 数分かかります。")
            rc = _pip_install(["torch", "torchvision", "--index-url", plan.index_url])
            if rc == 0 or (cancel_event is not None and cancel_event.is_set()):
                break
            on_log(f"⚠️ {plan.label} ({plan.tag}) の導入に失敗したため、次の互換バージョンへフォールバックします...")
    else:
        emit(0.32, "軽量 PyTorch (CPU版) をダウンロード＆導入中 (約 180 MB)...")
        on_log("📦 軽量 PyTorch (CPU版) をインストール中（CUDA は後からオンデマンド導入可能）...")
        rc = _pip_install(["torch", "torchvision", "--index-url", PYTORCH_CPU_INDEX])
    if rc != 0:
        if cancel_event is not None and cancel_event.is_set():
            return False, "ユーザーによりキャンセルされました。"
        return False, f"PyTorch のインストールに失敗しました (exit={rc})。"

    # 3. 基本ライブラリ（GUI・YOLO・OpenCV 等）
    emit(0.65, "基本ライブラリ (YOLO / OpenCV / GUI) を導入中...")
    on_log("📦 基本ライブラリ (ultralytics / opencv-python / customtkinter 等) をインストール中...")
    rc = _pip_install(list(CORE_BASE_PACKAGES))
    if rc != 0:
        if cancel_event is not None and cancel_event.is_set():
            return False, "ユーザーによりキャンセルされました。"
        return False, f"基本ライブラリのインストールに失敗しました (exit={rc})。"

    # 4. OpenVINO（選択時のみ）
    if install_openvino:
        emit(0.84, "OpenVINO (Intel NPU / iGPU / CPU 高速化) を導入中 (約 250 MB)...")
        on_log("⚡ OpenVINO ランタイムをインストール中...")
        rc = _pip_install([OPENVINO_PACKAGE_SPEC])
        if rc != 0:
            if cancel_event is not None and cancel_event.is_set():
                return False, "ユーザーによりキャンセルされました。"
            return False, f"OpenVINO のインストールに失敗しました (exit={rc})。"

    emit(1.0, "セットアップが完了しました！")
    on_log("✅ すべての選択コンポーネントの導入が完了しました！")
    return True, "セットアップが完了しました。"


def execute_backend_action(
    action: str,
    python_exe: Optional[Path] = None,
    on_log: Optional[Callable[[str], None]] = None,
    on_progress: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[bool, str, bool]:
    """
    オンデマンドで OpenVINO / NVIDIA CUDA 12.8 の追加導入・削除・切替を実行する。

    Returns:
        (成功フラグ, 結果メッセージ, アプリ再起動推奨フラグ)
    """
    log = on_log or (lambda _m: None)
    emit = on_progress or (lambda _r, _t: None)
    target_py = python_exe or Path(sys.executable)

    uv_exe = ensure_uv_available(log, emit, cancel_event)
    if cancel_event is not None and cancel_event.is_set():
        return False, "キャンセルされました。", False

    def _run_pip(subcmd: str, args: List[str]) -> int:
        if uv_exe is not None:
            return _run_streaming_cmd(
                [str(uv_exe), "pip", subcmd, "--python", str(target_py)] + args,
                log,
                cancel_event,
            )
        extra = ["-y"] if subcmd == "uninstall" else []
        return _run_streaming_cmd(
            [str(target_py), "-m", "pip", subcmd] + extra + args,
            log,
            cancel_event,
        )

    if action == "install_openvino":
        emit(0.25, "OpenVINO をダウンロード＆導入中 (約 250 MB)...")
        log("⚡ OpenVINO (Intel NPU / Intel iGPU / CPU 高速化) を導入しています...")
        rc = _run_pip("install", [OPENVINO_PACKAGE_SPEC])
        if rc != 0:
            return False, f"OpenVINO の導入に失敗しました (exit={rc})。", False
        emit(1.0, "OpenVINO の導入が完了しました！")
        needs_restart = "openvino" in sys.modules
        return True, "OpenVINO の導入が完了しました！", needs_restart

    if action == "remove_openvino":
        emit(0.35, "OpenVINO を削除中...")
        log("🗑 OpenVINO をアンインストールしています...")
        rc = _run_pip("uninstall", ["openvino", "openvino-telemetry"])
        if rc != 0:
            return False, f"OpenVINO の削除に失敗しました (exit={rc})。", False
        emit(1.0, "OpenVINO を削除しました。")
        return True, "OpenVINO を削除してディスク容量を解放しました。", ("openvino" in sys.modules)

    if action == "install_cuda":
        nv_info = detect_nvidia_gpu_info()
        primary_plan = select_optimal_cuda_plan(
            nv_info.name if nv_info else None,
            nv_info.driver_version if nv_info else None,
            nv_info.compute_cap if nv_info else None,
        )
        log(f"🧭 CUDA 自動判定: {primary_plan.label} ({primary_plan.reason})")
        rc = -1
        installed_plan = primary_plan
        for plan in _cuda_install_fallback_plans(primary_plan):
            installed_plan = plan
            emit(0.20, f"NVIDIA {plan.label} ({plan.tag}) 版 PyTorch をダウンロード＆導入中 (約 2.8 GB)...")
            log(f"⚡ NVIDIA {plan.label} ({plan.tag}) 対応 PyTorch (torch / torchvision) を導入しています...")
            rc = _run_pip(
                "install",
                [
                    "--force-reinstall",
                    "--no-deps",
                    "torch",
                    "torchvision",
                    "--index-url",
                    plan.index_url,
                ],
            )
            if rc != 0 and not (cancel_event is not None and cancel_event.is_set()):
                log("ℹ️ 依存パッケージを含めて再インストールします...")
                rc = _run_pip(
                    "install",
                    [
                        "--upgrade",
                        "--reinstall" if uv_exe else "--force-reinstall",
                        "torch",
                        "torchvision",
                        "--index-url",
                        plan.index_url,
                    ],
                )
            if rc == 0 or (cancel_event is not None and cancel_event.is_set()):
                break
            log(f"⚠️ {plan.label} ({plan.tag}) の導入に失敗したため、次の互換バージョンへフォールバックします...")

        if rc != 0:
            return False, f"NVIDIA {primary_plan.label} の導入に失敗しました (exit={rc})。", False
        emit(1.0, f"NVIDIA {installed_plan.label} の導入が完了しました！")
        return (
            True,
            f"NVIDIA {installed_plan.label} ({installed_plan.tag}) の導入が完了しました！",
            ("torch" in sys.modules),
        )

    if action == "switch_torch_cpu":
        emit(0.25, "軽量 CPU 版 PyTorch へ切り替え中 (約 180 MB)...")
        log("↩ PyTorch を軽量 CPU 版へ切り替えて約 3.5 GB の容量を解放します...")
        rc = _run_pip(
            "install",
            [
                "--force-reinstall",
                "--no-deps",
                "torch",
                "torchvision",
                "--index-url",
                PYTORCH_CPU_INDEX,
            ],
        )
        if rc != 0:
            return False, f"CPU 版への切り替えに失敗しました (exit={rc})。", False
        emit(1.0, "軽量 CPU 版へ切り替えました！")
        return True, "PyTorch を軽量 CPU 版へ切り替えました。", ("torch" in sys.modules)

    return False, f"不明なアクション: {action}", False


def launch_deferred_backend_updater(
    action: str,
    relaunch_script: Path,
    wait_pid: int,
    launcher_exe: Optional[Path] = None,
) -> bool:
    """
    Windows で torch DLL がロード済みのためインプレース置換できない場合に、
    現プロセス終了を待ってから安全にバックエンドを導入・自動再起動する外部プロセスを起動する。
    """
    try:
        if launcher_exe is not None and launcher_exe.is_file():
            cmd = [
                str(launcher_exe),
                "--upgrade-backend",
                action,
                "--wait-pid",
                str(wait_pid),
            ]
        else:
            # スクリプト実行環境では launcher.py を直接起動
            launcher_py = relaunch_script.parent / "launcher.py"
            if not launcher_py.is_file():
                return False
            py_exec = Path(sys.executable)
            pyw = py_exec.with_name("pythonw.exe")
            use_py = pyw if pyw.is_file() else py_exec
            cmd = [
                str(use_py),
                str(launcher_py),
                "--upgrade-backend",
                action,
                "--wait-pid",
                str(wait_pid),
                "--relaunch",
                str(relaunch_script),
            ]
        subprocess.Popen(cmd, close_fds=True)
        return True
    except Exception:
        return False


def wait_for_pid_exit(pid: int, timeout_sec: float = 20.0) -> None:
    """指定 PID が終了するまで待機する（Windows DLL ロック解除待ち用）。"""
    if pid <= 0:
        return
    deadline = time.perf_counter() + timeout_sec
    if os.name == "nt":
        import ctypes

        SYNCHRONIZE = 0x00100000
        WAIT_OBJECT_0 = 0x00000000
        handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, int(pid))
        if handle:
            try:
                ms = int(max(100, timeout_sec * 1000))
                ctypes.windll.kernel32.WaitForSingleObject(handle, ms)
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        time.sleep(0.6)
        return

    while time.perf_counter() < deadline:
        try:
            os.kill(pid, 0)
            time.sleep(0.2)
        except OSError:
            break
    time.sleep(0.3)
