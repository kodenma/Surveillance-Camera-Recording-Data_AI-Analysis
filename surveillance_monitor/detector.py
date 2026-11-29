"""YOLO 推論エンジン（OpenVINOキャッシュ・CUDA/CPU対応）、物体追跡・静止除外、アダプティブ閾値制御。"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import shutil
import threading
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from .constants import PERSON_CLASS_NAMES
from .system_utils import HardwareDevice, get_app_base_dir

# 複数デバイス（例: NPU + iGPU）が同時に OpenVINO 初回変換を行わないよう直列化するロック
_OPENVINO_EXPORT_LOCK = threading.Lock()


@dataclass
class DetectedObject:
    """1つの検出バウンディングボックス情報。"""

    class_id: int
    class_name: str
    conf: float
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    cx: float
    cy: float
    area_ratio: float
    is_person: bool
    is_moving: bool = True
    move_dist_px: float = 0.0
    static_frames: int = 0


@dataclass
class FrameDetectionResult:
    """1フレームの YOLO 検出＆動き判定サマリー。"""

    impact_score: float
    has_target: bool
    has_person: bool
    has_moving_target: bool
    should_trigger: bool
    skipped_as_static: bool
    motion_score: float
    trigger_desc: str
    objects: List[DetectedObject] = field(default_factory=list)


@dataclass
class _TrackState:
    """フレーム間で追跡する個別オブジェクト状態。"""

    class_name: str
    bbox: Tuple[float, float, float, float]
    cx: float
    cy: float
    anchor_cx: float
    anchor_cy: float
    last_seen_ts: float
    static_hits: int = 0


def calc_iou(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    """2つのバウンディングボックス間の IoU を計算する。"""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def calc_frame_motion(
    prev_gray: Optional[np.ndarray], curr_bgr: np.ndarray
) -> Tuple[float, np.ndarray, Optional[np.ndarray]]:
    """
    縮小グレースケール差分による高速・解像度非依存の画面動きスコアおよび差分マスク計算。

    Returns:
        (画面全体動き比率 0.0..1.0, 次フレーム比較用の縮小グレースケール画像, 2値差分マスクまたはNone)
    """
    # 320px 幅に正規化して解像度差を吸収しつつ高速化
    h, w = curr_bgr.shape[:2]
    target_w = 320
    if w > target_w:
        scale = target_w / float(w)
        small = cv2.resize(
            curr_bgr,
            (target_w, max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = curr_bgr

    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (11, 11), 0)
    if prev_gray is None or prev_gray.shape != gray.shape:
        return 0.0, gray, None

    delta = cv2.absdiff(prev_gray, gray)
    _, thresh = cv2.threshold(delta, 18, 255, cv2.THRESH_BINARY)
    score = float(np.count_nonzero(thresh)) / float(thresh.size)
    return score, gray, thresh


def calc_roi_motion_ratio(
    diff_mask: Optional[np.ndarray],
    bbox: Tuple[float, float, float, float],
    frame_shape: Tuple[int, ...],
) -> Optional[float]:
    """
    バウンディングボックス領域（周辺わずかな余白含む）のピクセル変化比率 (0.0..1.0) を計算する。
    diff_mask が None（基準フレーム無し）の場合は None を返す。
    """
    if diff_mask is None:
        return None
    fh, fw = frame_shape[:2]
    mh, mw = diff_mask.shape[:2]
    if fh <= 0 or fw <= 0 or mh <= 0 or mw <= 0:
        return None

    sx = mw / float(fw)
    sy = mh / float(fh)
    x1, y1, x2, y2 = bbox
    pad_x = max(2, int((x2 - x1) * sx * 0.1))
    pad_y = max(2, int((y2 - y1) * sy * 0.1))
    rx1 = max(0, int(x1 * sx) - pad_x)
    ry1 = max(0, int(y1 * sy) - pad_y)
    rx2 = min(mw, int(x2 * sx) + pad_x)
    ry2 = min(mh, int(y2 * sy) + pad_y)
    if rx2 <= rx1 or ry2 <= ry1:
        return 0.0

    roi = diff_mask[ry1:ry2, rx1:rx2]
    return float(np.count_nonzero(roi)) / float(roi.size)


_VEHICLE_CLASS_GROUP = {"car", "truck", "bus", "van"}


def _is_compatible_track_class(cls_a: str, cls_b: str, iou: float) -> bool:
    """同一物体トラックとして紐付け可能か判定（車両間の高重なりクラス揺らぎを許容）。"""
    if cls_a == cls_b:
        return True
    if cls_a in _VEHICLE_CLASS_GROUP and cls_b in _VEHICLE_CLASS_GROUP and iou >= 0.55:
        return True
    return False


class ObjectMotionTracker:
    """
    IoU と中心座標距離による複数オブジェクト対応の静止物体フィルタ。

    - 駐車車両が画面内に複数あっても個別に追跡し、走行車両と混同しない。
    - 同じ位置の駐車車両が car <-> truck のように分類揺らぎしても静止トラックを維持する。
    - 初回フレーム（背景登録）に最初から映っている車両は即トリガーせず静止基準として登録する。
    - 連続する録画ファイル間でも時間差が短ければトラックを引き継ぎ、分境界での誤トリガーを防ぐ。
    """

    def __init__(
        self,
        min_move_dist_px: float = 15.0,
        track_ttl_sec: float = 10.0,
        static_confirm_hits: int = 2,
    ) -> None:
        self.min_move_dist_px = float(min_move_dist_px)
        self.track_ttl_sec = float(track_ttl_sec)
        self.static_confirm_hits = int(static_confirm_hits)
        self._tracks: List[_TrackState] = []
        self._last_ts: Optional[float] = None
        self._initialized = False

    def reset(self) -> None:
        self._tracks.clear()
        self._last_ts = None
        self._initialized = False

    def update(
        self,
        detections: List[DetectedObject],
        timestamp_sec: float,
    ) -> List[DetectedObject]:
        """検出リストを既存トラックと照合し、各オブジェクトの is_moving / move_dist_px を更新する。"""
        # 時間が大きく飛んだ（別時間帯の動画へ移った）場合はトラックをリセット
        if self._last_ts is not None and abs(timestamp_sec - self._last_ts) > self.track_ttl_sec:
            self._tracks.clear()
            self._initialized = False
        self._last_ts = timestamp_sec

        # 初回基準フレーム：最初から映っている車両等は背景の既存物体として静止登録（人物は保護設定で別途扱う）
        if not self._initialized:
            self._initialized = True
            for det in detections:
                det.is_moving = det.is_person
                det.move_dist_px = 0.0
                det.static_frames = 0 if det.is_person else self.static_confirm_hits
                self._tracks.append(
                    _TrackState(
                        class_name=det.class_name,
                        bbox=det.bbox,
                        cx=det.cx,
                        cy=det.cy,
                        anchor_cx=det.cx,
                        anchor_cy=det.cy,
                        last_seen_ts=timestamp_sec,
                        static_hits=0 if det.is_person else self.static_confirm_hits,
                    )
                )
            return detections

        # 期限切れトラックを削除
        self._tracks = [
            tr
            for tr in self._tracks
            if (timestamp_sec - tr.last_seen_ts) <= self.track_ttl_sec
        ]

        used_track_indices = set()
        new_tracks: List[_TrackState] = []

        for det in detections:
            best_idx = -1
            best_score = -1.0
            best_step_dist = 0.0

            for idx, tr in enumerate(self._tracks):
                if idx in used_track_indices:
                    continue
                iou = calc_iou(det.bbox, tr.bbox)
                if not _is_compatible_track_class(det.class_name, tr.class_name, iou):
                    continue
                dist = math.hypot(det.cx - tr.cx, det.cy - tr.cy)
                bw = max(1.0, det.bbox[2] - det.bbox[0])
                bh = max(1.0, det.bbox[3] - det.bbox[1])
                max_match_dist = max(self.min_move_dist_px * 3.0, math.hypot(bw, bh) * 0.75)

                if iou >= 0.30 or dist <= max_match_dist:
                    match_score = iou * 2.0 - (dist / (max_match_dist + 1.0))
                    if match_score > best_score:
                        best_score = match_score
                        best_idx = idx
                        best_step_dist = dist

            if best_idx >= 0:
                used_track_indices.add(best_idx)
                tr = self._tracks[best_idx]
                anchor_dist = math.hypot(det.cx - tr.anchor_cx, det.cy - tr.anchor_cy)
                effective_move = max(best_step_dist, anchor_dist)

                if effective_move >= self.min_move_dist_px:
                    det.is_moving = True
                    det.move_dist_px = effective_move
                    det.static_frames = 0
                    tr.anchor_cx = det.cx
                    tr.anchor_cy = det.cy
                    tr.static_hits = 0
                else:
                    tr.static_hits += 1
                    det.move_dist_px = effective_move
                    det.static_frames = tr.static_hits
                    det.is_moving = tr.static_hits < self.static_confirm_hits

                tr.bbox = det.bbox
                tr.cx = det.cx
                tr.cy = det.cy
                tr.last_seen_ts = timestamp_sec
            else:
                # 新規出現物体：フレーム途中から現れたため移動（新出現）扱いとしてトラック登録
                det.is_moving = True
                det.move_dist_px = self.min_move_dist_px
                det.static_frames = 0
                new_tracks.append(
                    _TrackState(
                        class_name=det.class_name,
                        bbox=det.bbox,
                        cx=det.cx,
                        cy=det.cy,
                        anchor_cx=det.cx,
                        anchor_cy=det.cy,
                        last_seen_ts=timestamp_sec,
                        static_hits=0,
                    )
                )

        self._tracks.extend(new_tracks)
        return detections


class AdaptiveThresholdController:
    """
    LM Studio の判定結果に基づく安全なアダプティブ YOLO 閾値制御。

    - 無効時は常に base_conf をそのまま使用する。
    - 有効時は base_conf から開始し、連続「異常なし」で緩やかに引き上げる（上限付き）。
    - 「異常あり」または一定動画数 VLM 未送信が続くと base_conf 側へ自動復帰し、永久失明を防ぐ。
    """

    def __init__(self, base_conf: float, enabled: bool) -> None:
        self.base_conf = round(max(0.05, min(0.95, float(base_conf))), 2)
        self.enabled = bool(enabled)
        self.max_conf = round(min(0.80, self.base_conf + 0.15), 2)
        self.current_conf = self.base_conf
        self._consecutive_normal = 0
        self._quiet_videos = 0

    def update_settings(self, base_conf: float, enabled: bool) -> None:
        """実行中の設定変更を安全に反映する。"""
        self.base_conf = round(max(0.05, min(0.95, float(base_conf))), 2)
        self.enabled = bool(enabled)
        self.max_conf = round(min(0.80, self.base_conf + 0.15), 2)
        if not self.enabled:
            self.current_conf = self.base_conf
            self._consecutive_normal = 0
            self._quiet_videos = 0
        else:
            self.current_conf = max(self.base_conf, min(self.max_conf, self.current_conf))

    def on_vlm_result(self, is_abnormal: bool) -> Optional[str]:
        """VLM 判定結果を受けて閾値を更新し、変更があればログ用メッセージを返す。"""
        if not self.enabled:
            return None

        self._quiet_videos = 0
        prev = self.current_conf

        if is_abnormal:
            self._consecutive_normal = 0
            self.current_conf = self.base_conf
        else:
            self._consecutive_normal += 1
            if self._consecutive_normal >= 2:
                self.current_conf = round(min(self.max_conf, self.current_conf + 0.03), 2)

        if self.current_conf != prev:
            label = "異常あり" if is_abnormal else "異常なし"
            return (
                f"⚡ [アダプティブ制御] AI判定『{label}』 -> "
                f"YOLO Conf: {prev:.2f} -> {self.current_conf:.2f} "
                f"(基準: {self.base_conf:.2f}, 上限: {self.max_conf:.2f})"
            )
        return None

    def on_video_finished_without_trigger(self) -> Optional[str]:
        """トリガー0件の動画が続いた場合、閾値を徐々に base_conf へ戻す（永久失明防止）。"""
        if not self.enabled or self.current_conf <= self.base_conf:
            return None

        self._quiet_videos += 1
        if self._quiet_videos >= 3:
            prev = self.current_conf
            self.current_conf = round(max(self.base_conf, self.current_conf - 0.03), 2)
            self._quiet_videos = 0
            if self.current_conf != prev:
                return (
                    f"⚡ [アダプティブ回復] 連続未検知のため YOLO Conf を緩和: "
                    f"{prev:.2f} -> {self.current_conf:.2f}"
                )
        return None


def _parse_openvino_precision(precision_label: str) -> Tuple[str, bool, bool]:
    """UI 選択肢文字列から (タグ, half, int8) を返す。"""
    upper = (precision_label or "").upper()
    if "INT8" in upper:
        return "int8", False, True
    if "FP32" in upper:
        return "fp32", False, False
    return "fp16", True, False


def _resolve_model_source(
    model_input: str, base_dir: Path, cache_root: Path, log_fn: Callable[[str], None]
) -> str:
    """モデル選択値（'自動' やファイル名・パス）を実パス／書き込み可能なモデルキャッシュ先へ解決する。"""
    raw = (model_input or "").strip()
    if not raw or raw == "自動":
        for candidate in (base_dir / "best.pt", cache_root / "best.pt", Path.cwd() / "best.pt"):
            if candidate.is_file():
                log_fn(f"🤖 『自動』判定: カスタム学習モデル ({candidate.name}) を使用します。")
                return str(candidate)
        log_fn("🤖 『自動』判定: 標準モデル (yolo26s.pt) を使用します。")
        raw = "yolo26s.pt"

    # 既存のファイルまたは OpenVINO モデルフォルダがそのまま指定された場合
    p = Path(raw)
    if p.exists():
        return str(p)
    local_candidate = base_dir / raw
    if local_candidate.exists():
        return str(local_candidate)

    # 旧バージョン設定値 "*_int8_openvino_model" 等が未生成のまま残っていた場合は .pt 名に自動補正
    if raw.endswith("_openvino_model"):
        stem = raw.replace("_int8_openvino_model", "").replace("_fp16_openvino_model", "").replace("_openvino_model", "")
        corrected = f"{stem}.pt"
        log_fn(f"ℹ️ 未生成の OpenVINO フォルダ名 '{raw}' をベースモデル '{corrected}' に補正しました。")
        raw = corrected

    # Program Files 等の読み取り専用ディレクトリでも安全に自動ダウンロードできるようキャッシュ先へ解決
    if "/" not in raw and "\\" not in raw and raw.lower().endswith(".pt"):
        models_dir = cache_root / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        for existing in (base_dir / raw, models_dir / raw, Path.cwd() / raw):
            if existing.is_file():
                return str(existing)
        return str(models_dir / raw)

    return raw


class YoloDetector:
    """マルチハードウェア対応（NVIDIA CUDA FP16 / Intel OpenVINO / CPU）の YOLO 推論ラッパー。"""

    def __init__(
        self,
        model,
        backend: str,
        device_arg: str,
        device_label: str,
        imgsz: int,
        cuda_fp16_kwarg: Optional[Tuple[str, object]] = None,
    ) -> None:
        self.model = model
        self.backend = backend
        self.device_arg = device_arg
        self.device_label = device_label
        self.imgsz = imgsz
        self._cuda_fp16_kwarg = cuda_fp16_kwarg
        self.use_half_cuda = cuda_fp16_kwarg is not None
        self.names: Dict[int, str] = getattr(model, "names", {}) or {}
        # クラス名(小文字) -> クラスID の逆引きキャッシュ（predict時の classes= 事前フィルタ高速化用）
        self._name_to_ids: Dict[str, List[int]] = {}
        for cid, cname in self.names.items():
            key = str(cname).lower()
            self._name_to_ids.setdefault(key, []).append(int(cid))
        self._cached_target_key: Optional[Tuple[str, ...]] = None
        self._cached_cls_ids: Optional[List[int]] = None
        self._cached_target_set: Optional[set[str]] = None

    def get_predict_precision_kwargs(self) -> Dict[str, object]:
        """Ultralytics バージョンに応じた警告なしの FP16 推論引数を返す。"""
        if self._cuda_fp16_kwarg is not None:
            k, v = self._cuda_fp16_kwarg
            return {k: v}
        return {}

    def release(self) -> None:
        """モデル参照と GPU キャッシュを明示解放する。"""
        is_cuda = self.backend == "pytorch" and "cuda" in str(self.device_arg).lower()
        self.model = None
        if is_cuda:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    @classmethod
    def load(
        cls,
        model_input: str,
        hw_device: HardwareDevice,
        openvino_precision: str,
        imgsz: int,
        cache_root: Path,
        log_fn: Callable[[str], None],
    ) -> "YoloDetector":
        """指定モデルとデバイスで YOLO をロードし、ウォームアップ確認＆段階的フォールバックを行う。"""
        from ultralytics import YOLO

        base_dir = get_app_base_dir()
        resolved_source = _resolve_model_source(model_input, base_dir, cache_root, log_fn)
        is_existing_ov_dir = os.path.isdir(resolved_source) and any(
            f.endswith(".xml") for f in os.listdir(resolved_source)
        )

        # OpenVINO バックエンドの場合：キャッシュ確認 → 必要時のみエクスポート
        if hw_device.backend == "openvino" or is_existing_ov_dir:
            ov_dir: Optional[Path] = None
            if is_existing_ov_dir:
                ov_dir = Path(resolved_source)
            else:
                prec_tag, use_half, use_int8 = _parse_openvino_precision(openvino_precision)
                model_stem = Path(resolved_source).stem
                ov_cache_dir = cache_root / "openvino_cache"
                ov_cache_dir.mkdir(parents=True, exist_ok=True)
                target_cache = ov_cache_dir / f"{model_stem}_{prec_tag}_img{imgsz}_openvino_model"

                with _OPENVINO_EXPORT_LOCK:
                    if target_cache.is_dir() and any(target_cache.glob("*.xml")):
                        log_fn(f"⚡ キャッシュ済み OpenVINO モデルを再利用します: {target_cache.name}")
                        ov_dir = target_cache
                    else:
                        log_fn(
                            f"⚙️ OpenVINO モデル ({prec_tag.upper()}, imgsz={imgsz}, batch=1) を初回変換中... "
                            f"(元モデル: {Path(resolved_source).name})"
                        )
                        pt_model = None
                        try:
                            pt_model = YOLO(resolved_source)
                            # YOLO26 / Ultralytics 8.4 最適設定:
                            # batch=1 (NPU LATENCY モード自動選択), dynamic=False, quantize=16/8
                            export_kwargs: Dict[str, object] = {
                                "format": "openvino",
                                "imgsz": imgsz,
                                "batch": 1,
                                "dynamic": False,
                            }
                            if use_int8:
                                export_kwargs["quantize"] = 8
                            elif use_half:
                                export_kwargs["quantize"] = 16

                            try:
                                exported = pt_model.export(**export_kwargs)
                            except (TypeError, SyntaxError, ValueError):
                                # 旧 Ultralytics (<8.4) 互換フォールバック
                                legacy_kwargs: Dict[str, object] = {
                                    "format": "openvino",
                                    "imgsz": imgsz,
                                    "batch": 1,
                                    "dynamic": False,
                                    "half": use_half,
                                }
                                if use_int8:
                                    legacy_kwargs["int8"] = True
                                exported = pt_model.export(**legacy_kwargs)

                            exported_path = Path(str(exported)).resolve()
                            if exported_path != target_cache.resolve():
                                if target_cache.exists():
                                    shutil.rmtree(target_cache, ignore_errors=True)
                                shutil.move(str(exported_path), str(target_cache))
                            ov_dir = target_cache
                            log_fn(f"✨ OpenVINO モデルを作成・キャッシュしました: {target_cache.name}")
                        except Exception as ex:
                            log_fn(f"⚠️ OpenVINO 変換に失敗したため PyTorch CPU 推論へフォールバックします: {ex}")
                            ov_dir = None
                        finally:
                            pt_model = None

            if ov_dir is not None:
                # 指定 OpenVINO デバイスでロード＆ウォームアップ
                # NPU で超大型モデル (yolo26l/x 等) がメモリ不足になった場合は xpu -> cpu へ段階フォールバック
                try_devices = [hw_device.device_arg]
                if hw_device.device_arg == "npu":
                    try_devices.append("xpu")
                if "cpu" not in try_devices:
                    try_devices.append("cpu")

                for dev_arg in try_devices:
                    try:
                        log_fn(f"📦 OpenVINO モデルを device='{dev_arg}' にロード＆検証中...")
                        ov_model = YOLO(str(ov_dir), task="detect")
                        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
                        _ = ov_model(
                            dummy, device=dev_arg, imgsz=imgsz, conf=0.5, max_det=100, verbose=False
                        )
                        if dev_arg == hw_device.device_arg:
                            label = hw_device.label
                        elif dev_arg == "xpu":
                            label = "Intel iGPU (OpenVINO 自動フォールバック)"
                        else:
                            label = "CPU (OpenVINO 自動フォールバック)"
                        log_fn(f"✅ 推論準備完了: {label} (device='{dev_arg}')")
                        return cls(
                            model=ov_model,
                            backend="openvino",
                            device_arg=dev_arg,
                            device_label=label,
                            imgsz=imgsz,
                            cuda_fp16_kwarg=None,
                        )
                    except Exception as ex:
                        log_fn(f"⚠️ OpenVINO device='{dev_arg}' での推論初期化に失敗: {ex}")

        # PyTorch バックエンド (NVIDIA CUDA FP16 [quantize=16 優先 -> half=True 互換] -> FP32 -> CPU)
        log_fn(f"📦 PyTorch YOLO モデルをロード中: {Path(resolved_source).name}")
        pt_model = YOLO(resolved_source)
        try_pt_plans: List[Tuple[str, Optional[Tuple[str, object]]]] = []
        if hw_device.backend == "pytorch" and "cuda" in str(hw_device.device_arg).lower():
            try_pt_plans.append((hw_device.device_arg, ("quantize", 16)))  # Ultralytics 8.4+ 警告なし FP16
            try_pt_plans.append((hw_device.device_arg, ("half", True)))    # 旧 Ultralytics 互換 FP16
            try_pt_plans.append((hw_device.device_arg, None))              # FP32 フォールバック
        try_pt_plans.append(("cpu", None))

        last_err: Optional[Exception] = None
        for dev_arg, fp16_kw in try_pt_plans:
            try:
                dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
                extra_kw = {fp16_kw[0]: fp16_kw[1]} if fp16_kw is not None else {}
                _ = pt_model(
                    dummy,
                    device=dev_arg,
                    imgsz=imgsz,
                    conf=0.5,
                    max_det=100,
                    verbose=False,
                    **extra_kw,
                )
                prec_note = " FP16" if fp16_kw is not None else ""
                label = (
                    f"{hw_device.label}{prec_note}"
                    if dev_arg == hw_device.device_arg
                    else "CPU (PyTorch 自動フォールバック)"
                )
                log_fn(f"✅ 推論準備完了: {label} (device='{dev_arg}', fp16={fp16_kw is not None})")
                return cls(
                    model=pt_model,
                    backend="pytorch",
                    device_arg=dev_arg,
                    device_label=label,
                    imgsz=imgsz,
                    cuda_fp16_kwarg=fp16_kw,
                )
            except Exception as ex:
                last_err = ex
                log_fn(f"⚠️ PyTorch device='{dev_arg}' (fp16={fp16_kw}) 初期化失敗: {ex}")

        raise RuntimeError(f"YOLO モデルのロードおよび推論初期化に失敗しました: {last_err}")

    def _resolve_target_class_ids(
        self, target_classes: Sequence[str]
    ) -> Optional[List[int]]:
        """対象クラス名リストがすべてモデル定義クラスに解決できる場合、事前フィルタ用 ID リストを返す。"""
        if not target_classes or not self._name_to_ids:
            return None
        ids: List[int] = []
        for raw in target_classes:
            key = raw.strip().lower()
            if not key:
                continue
            matched = self._name_to_ids.get(key)
            if matched:
                ids.extend(matched)
            elif key.isdigit() and int(key) in self.names:
                ids.append(int(key))
            else:
                # 未知のカスタムクラス名が混ざる場合はモデル側で弾かず Python 側照合へ任せる
                return None
        return sorted(set(ids)) if ids else None

    def _get_cached_target_filter(
        self, target_classes: Sequence[str]
    ) -> Tuple[Optional[List[int]], Optional[set[str]]]:
        key = tuple(target_classes) if target_classes else ()
        if self._cached_target_key != key:
            self._cached_target_key = key
            self._cached_cls_ids = self._resolve_target_class_ids(key)
            self._cached_target_set = (
                {c.strip().lower() for c in key if c.strip()} if key else None
            )
        return self._cached_cls_ids, self._cached_target_set

    def predict_frame(
        self,
        frame: np.ndarray,
        conf: float,
        min_area_ratio: float,
        target_classes: Sequence[str],
        tracker: ObjectMotionTracker,
        timestamp_sec: float,
        motion_score: float,
        ignore_static_objects: bool,
        protect_static_person: bool,
        diff_mask: Optional[np.ndarray] = None,
    ) -> FrameDetectionResult:
        """1フレームを推論し、検出結果・動き・トリガー要否を構造化して返す。"""
        cls_ids, target_set = self._get_cached_target_filter(target_classes)

        predict_kwargs: Dict[str, object] = {
            "device": self.device_arg,
            "conf": conf,
            "imgsz": self.imgsz,
            "max_det": 100,
            "verbose": False,
        }
        if self._cuda_fp16_kwarg is not None:
            predict_kwargs[self._cuda_fp16_kwarg[0]] = self._cuda_fp16_kwarg[1]
        if cls_ids is not None:
            predict_kwargs["classes"] = cls_ids

        res = self.model(frame, **predict_kwargs)[0]

        h, w = frame.shape[:2]
        frame_area = float(max(1, w * h))

        objects: List[DetectedObject] = []
        boxes = getattr(res, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            # CUDA 時の GPU->CPU 同期をフレーム当たり1回に集約（高速化）
            xyxy_np = boxes.xyxy.cpu().numpy()
            conf_np = boxes.conf.cpu().numpy()
            cls_np = boxes.cls.cpu().numpy()
            names = self.names

            for i in range(len(cls_np)):
                cls_id = int(cls_np[i])
                box_conf = float(conf_np[i])
                if box_conf < conf:
                    continue
                cls_name = (
                    str(names[cls_id]).lower()
                    if cls_id in names
                    else str(cls_id).lower()
                )
                if cls_ids is None and target_set is not None and cls_name not in target_set:
                    continue

                x1 = float(xyxy_np[i, 0])
                y1 = float(xyxy_np[i, 1])
                x2 = float(xyxy_np[i, 2])
                y2 = float(xyxy_np[i, 3])
                area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / frame_area
                if area_ratio < min_area_ratio:
                    continue

                objects.append(
                    DetectedObject(
                        class_id=cls_id,
                        class_name=cls_name,
                        conf=box_conf,
                        bbox=(x1, y1, x2, y2),
                        cx=(x1 + x2) * 0.5,
                        cy=(y1 + y2) * 0.5,
                        area_ratio=area_ratio,
                        is_person=(cls_name in PERSON_CLASS_NAMES),
                    )
                )

        # 複数物体トラッキングにより静止 / 移動を更新
        tracker.update(objects, timestamp_sec)

        # 物理ピクセル検証: 静止除外ONのとき、非人物オブジェクトのROI領域にピクセル変化がほぼ無ければ
        # 信頼度境界での検出チラつき・ボックス揺らぎによる誤「移動」判定を静止へ補正する
        if ignore_static_objects and diff_mask is not None:
            for obj in objects:
                if obj.is_moving and not obj.is_person:
                    roi_ratio = calc_roi_motion_ratio(diff_mask, obj.bbox, frame.shape)
                    if roi_ratio is not None and roi_ratio < 0.015 and motion_score < 0.003:
                        obj.is_moving = False

        max_score = 0.0
        has_target = len(objects) > 0
        has_person = any(o.is_person for o in objects)
        has_moving = any(o.is_moving for o in objects)
        has_protected_person = protect_static_person and has_person

        details: List[str] = []
        for obj in objects:
            weight = 4.0 if obj.is_person else 2.0
            max_score = max(max_score, obj.area_ratio * obj.conf * weight)
            state_tag = "移動" if obj.is_moving else f"静止({obj.static_frames})"
            details.append(
                f"{obj.class_name}({obj.conf:.2f}, {obj.area_ratio * 100:.1f}%, {state_tag})"
            )

        # 静止物体除外の最終判定:
        # - ターゲットが存在しない -> トリガーしない
        # - 静止除外ON かつ 移動物体ゼロ かつ 保護対象人物なし -> 静止スキップ
        skipped_as_static = False
        should_trigger = False
        if has_target:
            if ignore_static_objects and (not has_moving) and (not has_protected_person):
                skipped_as_static = True
            else:
                should_trigger = True

        return FrameDetectionResult(
            impact_score=max_score,
            has_target=has_target,
            has_person=has_person,
            has_moving_target=has_moving,
            should_trigger=should_trigger,
            skipped_as_static=skipped_as_static,
            motion_score=motion_score,
            trigger_desc=", ".join(details) if details else "対象なし",
            objects=objects,
        )
