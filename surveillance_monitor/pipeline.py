"""異種マルチハードウェア動的並列 YOLO＋一時停止/再開＋実行中設定ホットリロード対応パイプライン。"""

from __future__ import annotations

from collections import deque
import csv
from dataclasses import dataclass, field
from datetime import timedelta
import gc
import os
from pathlib import Path
import queue
import threading
import time
import traceback
from typing import Callable, Dict, List, Optional, Sequence
import cv2

from .config import AppConfig
from .detector import (
    AdaptiveThresholdController,
    ObjectMotionTracker,
    YoloDetector,
    calc_frame_motion,
)
from .system_utils import (
    HardwareDevice,
    PreventSleep,
    get_writable_data_dir,
    save_image_safe,
)
from .video_utils import (
    format_relative_video_label,
    get_sorted_videos,
    iter_video_frames,
    parse_video_start_datetime,
)
from .vlm_client import VlmFramePayload, analyze_frames_batch


def _short_device_tag(dev: HardwareDevice) -> str:
    """速度メトリクス表示用の短いデバイス略称を返す。"""
    mapping = {
        "ov_npu": "NPU",
        "ov_gpu": "iGPU",
        "cuda": "CUDA",
        "ov_cpu": "OV-CPU",
        "torch_cpu": "CPU",
    }
    return mapping.get(dev.key, dev.key.upper())


@dataclass
class PipelineStats:
    """解析統計カウンタ。"""

    total_videos: int = 0
    completed_videos: int = 0
    scanned_frames: int = 0
    triggered_frames: int = 0
    static_skipped_frames: int = 0
    vlm_batches_sent: int = 0
    vlm_frames_evaluated: int = 0
    vlm_total_sec: float = 0.0
    vlm_errors: int = 0
    abnormal_events: int = 0
    saved_images: int = 0
    active_devices: int = 1
    started_at: float = 0.0
    active_elapsed_sec: float = 0.0


@dataclass
class ProgressSnapshot:
    """GUI プログレスバーおよび速度メトリクス更新用スナップショット。"""

    ratio: float  # 0.0 .. 1.0
    completed_videos: int
    total_videos: int
    current_video_label: str
    phase_text: str
    eta_text: str
    is_paused: bool = False
    yolo_fps_ma: Optional[float] = None
    yolo_ms_ma: Optional[float] = None
    per_device_fps: Dict[str, float] = field(default_factory=dict)
    vlm_sec_per_frame_ma: Optional[float] = None
    vlm_last_batch_sec: Optional[float] = None
    vlm_last_batch_frames: int = 0
    vlm_queue_pending: int = 0
    vlm_queue_max: int = 50
    abnormal_events: int = 0
    saved_images: int = 0


class AnalysisPipeline:
    """
    複数ハードウェア（NPU / iGPU / CUDA / CPU）で動画を並列スキャンし、
    省メモリ JPEG 圧縮キュー（既定上限 50 件）経由で非同期 VLM 解析を行うパイプライン。

    サポートするランタイム制御:
    - pause() / resume(): YOLO ワーカーおよび VLM ワーカー双方の安全な一時停止・再開（ETA も停止時間除外）
    - update_live_config(): 動作中の詳細設定・プロンプト・検出クラス・LM設定のリアルタイム反映
    - update_active_devices(): 動作中の並列推論デバイスの動的追加（スポーン）・離脱（優雅終了）
    """

    def __init__(
        self,
        config: AppConfig,
        hw_device: Optional[HardwareDevice] = None,
        hw_devices: Optional[Sequence[HardwareDevice]] = None,
        on_log: Optional[Callable[[str], None]] = None,
        on_debug: Optional[Callable[[str], None]] = None,
        on_progress: Optional[Callable[[ProgressSnapshot], None]] = None,
        on_finish: Optional[Callable[[PipelineStats, bool], None]] = None,
        on_image_saved: Optional[Callable[[Path], None]] = None,
        max_videos: Optional[int] = None,
    ) -> None:
        self.cfg = config.sanitized()
        if hw_devices:
            self.hw_devices: List[HardwareDevice] = list(hw_devices)
        elif hw_device is not None:
            self.hw_devices = [hw_device]
        else:
            raise ValueError("hw_device または hw_devices を1つ以上指定してください。")

        self.on_log = on_log or (lambda _m: None)
        self.on_debug = on_debug or (lambda _m: None)
        self.on_progress = on_progress or (lambda _snap: None)
        self.on_finish = on_finish or (lambda _stats, _stopped: None)
        self.on_image_saved = on_image_saved or (lambda _p: None)
        self.max_videos = max_videos

        self.stop_event = threading.Event()
        self._pause_event = threading.Event()  # set = 一時停止中, clear = 稼働中
        self._pause_started_at: Optional[float] = None
        self._paused_total_sec: float = 0.0

        self.stats = PipelineStats()
        self._cfg_lock = threading.Lock()
        self._csv_lock = threading.Lock()
        self._adaptive_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._metrics_lock = threading.Lock()
        self._workers_lock = threading.Lock()

        # 実行中の参照（動的設定反映・動的デバイス追加/離脱で使用）
        self._adaptive: Optional[AdaptiveThresholdController] = None
        self._is_running_loop = False
        self._video_queue: Optional["queue.Queue[tuple[int, str]]"] = None
        self._enqueue_batch_fn: Optional[Callable[[List[VlmFramePayload]], None]] = None
        self._cache_root: Path = get_writable_data_dir()
        # key -> (Thread, worker_stop_event, dev_tag)
        self._active_workers: Dict[str, tuple[threading.Thread, threading.Event, str]] = {}
        self._spawning_keys: set[str] = set()

        # メトリクス
        self._per_dev_frame_times: Dict[str, "deque[float]"] = {}
        self._worker_in_video_ratio: Dict[str, float] = {}
        self._worker_current_video: Dict[str, str] = {}
        self._vlm_spf_samples: "deque[float]" = deque(maxlen=10)
        self._vlm_last_batch_sec: Optional[float] = None
        self._vlm_last_batch_frames: int = 0
        self._vlm_queue_pending: int = 0
        self._last_progress_emit = 0.0

    # --------------------------------------------------
    # ランタイム制御 API（GUI メインスレッドから安全に呼び出し可能）
    # --------------------------------------------------
    @property
    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def pause(self) -> None:
        if not self._pause_event.is_set() and not self.stop_event.is_set():
            with self._metrics_lock:
                self._pause_started_at = time.perf_counter()
            self._pause_event.set()
            self.on_log("⏸ 解析を一時停止しました（現在のフレーム・API処理の区切りで待機します）。")
            self._emit_progress_snapshot(phase_text="一時停止中", force=True)

    def resume(self) -> None:
        if self._pause_event.is_set():
            with self._metrics_lock:
                if self._pause_started_at is not None:
                    self._paused_total_sec += max(0.0, time.perf_counter() - self._pause_started_at)
                    self._pause_started_at = None
            self._pause_event.clear()
            self.on_log("▶ 解析を再開しました。")
            self._emit_progress_snapshot(phase_text="解析中", force=True)

    def request_stop(self) -> None:
        with self._metrics_lock:
            if self._pause_started_at is not None:
                self._paused_total_sec += max(0.0, time.perf_counter() - self._pause_started_at)
                self._pause_started_at = None
        self.stop_event.set()
        if self._pause_event.is_set():
            self._pause_event.clear()

    def _wait_if_paused(self, worker_stop: Optional[threading.Event] = None) -> bool:
        """一時停止中なら解除・停止要求・ワーカー離脱まで待機する。続行可能なら True。"""
        while self._pause_event.is_set() and not self.stop_event.is_set():
            if worker_stop is not None and worker_stop.is_set():
                return False
            time.sleep(0.1)
        if worker_stop is not None and worker_stop.is_set():
            return False
        return not self.stop_event.is_set()

    def _get_live_cfg(self) -> AppConfig:
        with self._cfg_lock:
            return self.cfg

    def update_live_config(self, new_cfg: AppConfig) -> List[str]:
        """
        実行中に変更可能な設定項目をホットリロード反映し、変更された項目名リストを返す。
        ロック対象（動画/保存フォルダ・YOLOモデル・imgsz・OpenVINO量子化・キュー上限）は維持する。
        """
        sanitized = new_cfg.sanitized()
        hot_fields = [
            ("target_classes", "検出対象クラス"),
            ("base_yolo_conf", "初期信頼度閾値"),
            ("min_area_ratio", "最小検出面積比"),
            ("use_adaptive_threshold", "アダプティブ閾値制御"),
            ("ignore_static_objects", "静止物体フィルタ"),
            ("protect_static_person", "人物の滞留保護"),
            ("min_move_dist_px", "最小移動量閾値"),
            ("normal_interval_sec", "通常時サンプリング"),
            ("high_interval_sec", "検知時サンプリング"),
            ("tracking_duration_sec", "検知時追跡時間"),
            ("min_collect_interval_sec", "VLM最小収集間隔"),
            ("event_gap_flush_sec", "別イベント区切り時間差"),
            ("lm_url", "LM Studio URL"),
            ("lm_model", "VLMモデル名"),
            ("vlm_batch_size", "1回最大バッチ枚数"),
            ("max_img_size", "画像リサイズ最大長"),
            ("max_tokens", "Max Tokens"),
            ("vlm_timeout_sec", "APIタイムアウト"),
            ("disable_thinking", "高速モード(思考抑制)"),
            ("prompt_text", "AI解析プロンプト"),
            ("save_person_on_normal", "異常なし時の人物保存"),
            ("debug_mode", "デバッグログ保存"),
        ]

        changed_labels: List[str] = []
        with self._cfg_lock:
            for attr, label in hot_fields:
                old_v = getattr(self.cfg, attr)
                new_v = getattr(sanitized, attr)
                if old_v != new_v:
                    setattr(self.cfg, attr, new_v)
                    changed_labels.append(label)

        if self._adaptive is not None:
            with self._adaptive_lock:
                self._adaptive.update_settings(
                    base_conf=sanitized.base_yolo_conf,
                    enabled=sanitized.use_adaptive_threshold,
                )

        if changed_labels:
            self.on_log(
                f"🔄 [実行中設定反映] {', '.join(changed_labels)} をリアルタイム適用しました。"
            )
        return changed_labels

    def update_active_devices(self, desired_devices: Sequence[HardwareDevice]) -> None:
        """
        実行中に並列推論デバイスの追加・離脱を動的に反映する。
        - 新規追加デバイス: バックグラウンドでモデルをロードし、動画キューへ即合流させる。
        - 解除デバイス: 現在処理中の動画完了後に優雅離脱（最低1基は維持）。
        """
        if not self._is_running_loop or self.stop_event.is_set():
            return

        desired_by_key = {d.key: d for d in desired_devices}
        if not desired_by_key:
            self.on_log("⚠️ 並列推論デバイスは最低 1 基必要です（全解除はスキップされました）。")
            return

        to_add: List[HardwareDevice] = []
        to_remove: List[tuple[str, threading.Event, str]] = []
        to_cancel_remove: List[str] = []

        with self._workers_lock:
            current_keys = set(self._active_workers.keys()) | set(self._spawning_keys)
            for key, dev in desired_by_key.items():
                if key in self._active_workers:
                    _thr, w_stop, tag = self._active_workers[key]
                    if w_stop.is_set():
                        # 離脱予約中だったが再チェックされた場合はそのまま稼働継続
                        w_stop.clear()
                        to_cancel_remove.append(tag)
                elif key not in current_keys:
                    self._spawning_keys.add(key)
                    to_add.append(dev)

            remaining_after_remove = [
                k for k in self._active_workers.keys() if k in desired_by_key
            ]
            # 追加予定も含め最低1基残る場合のみ離脱を許可
            for key, (thr, w_stop, tag) in list(self._active_workers.items()):
                if key not in desired_by_key:
                    if remaining_after_remove or to_add:
                        if not w_stop.is_set():
                            to_remove.append((key, w_stop, tag))
                    else:
                        self.on_log(f"⚠️ 最後の稼働デバイス ({tag}) は離脱できません。")

        for tag in to_cancel_remove:
            self.on_log(f"🔄 [デバイス離脱キャンセル] {tag} の稼働を継続します。")

        for key, w_stop, tag in to_remove:
            w_stop.set()
            self.on_log(f"🔄 [デバイス動的離脱] {tag} の停止を予約しました（現在の動画完了後に離脱します）。")

        for dev in to_add:
            threading.Thread(
                target=self._spawn_device_worker_async,
                args=(dev,),
                name=f"DeviceSpawner-{dev.key}",
                daemon=True,
            ).start()

    def _spawn_device_worker_async(self, hw_dev: HardwareDevice) -> None:
        """実行中に追加されたデバイスのモデルをロードし、ワーカーを動的合流させる。"""
        tag = _short_device_tag(hw_dev)
        try:
            if self.stop_event.is_set() or not self._is_running_loop:
                return
            self.on_log(f"🔄 [デバイス動的追加] {hw_dev.label} のモデルをロード中...")
            live_cfg = self._get_live_cfg()
            det = YoloDetector.load(
                model_input=live_cfg.yolo_model,
                hw_device=hw_dev,
                openvino_precision=live_cfg.openvino_precision,
                imgsz=live_cfg.yolo_imgsz,
                cache_root=self._cache_root,
                log_fn=self.on_log,
            )
            if self.stop_event.is_set() or not self._is_running_loop:
                det.release()
                return
            self._launch_worker_thread(hw_dev, tag, det)
            self._tune_opencv_threads()
            self.on_log(f"✅ [デバイス動的追加完了] {tag} ({det.device_arg}) が並列解析に合流しました！")
        except Exception as exc:
            self.on_log(f"⚠️ [デバイス動的追加失敗] {hw_dev.label}: {exc}")
        finally:
            with self._workers_lock:
                self._spawning_keys.discard(hw_dev.key)

    def _tune_opencv_threads(self) -> None:
        """並列ワーカー数に応じて OpenCV 内部スレッド数を調整し CPU 過飽和を防止する。"""
        try:
            with self._workers_lock:
                active_n = max(1, len(self._active_workers))
            cores = os.cpu_count() or 4
            if active_n >= 2:
                cv2.setNumThreads(max(2, cores // (active_n + 1)))
            else:
                cv2.setNumThreads(max(2, cores // 2))
        except Exception:
            pass

    def _launch_worker_thread(
        self, hw_dev: HardwareDevice, dev_tag: str, detector: YoloDetector
    ) -> None:
        worker_stop = threading.Event()
        t = threading.Thread(
            target=self._yolo_device_worker,
            args=(hw_dev, dev_tag, detector, worker_stop),
            name=f"YoloWorker-{dev_tag}",
            daemon=True,
        )
        with self._workers_lock:
            self._active_workers[hw_dev.key] = (t, worker_stop, dev_tag)
            with self._stats_lock:
                self.stats.active_devices = max(self.stats.active_devices, len(self._active_workers))
        t.start()

    # --------------------------------------------------
    # メイン実行ループ
    # --------------------------------------------------
    def run(self) -> PipelineStats:
        """メイン解析パイプラインを実行する。"""
        self.stats = PipelineStats(started_at=time.perf_counter())
        vlm_q_max = max(4, int(self.cfg.vlm_queue_max_size))
        vlm_queue: "queue.Queue[Optional[List[VlmFramePayload]]]" = queue.Queue(maxsize=vlm_q_max)
        vlm_worker_thread: Optional[threading.Thread] = None
        adaptive = AdaptiveThresholdController(
            base_conf=self.cfg.base_yolo_conf,
            enabled=self.cfg.use_adaptive_threshold,
        )
        self._adaptive = adaptive

        try:
            with PreventSleep():
                # 1. 設定検証
                ok, err_msg = self.cfg.validate_for_run()
                if not ok:
                    self.on_log(f"❌ 設定エラー: {err_msg}")
                    return self.stats

                # 2. 動画ファイル一覧を走査
                self._emit_progress(0.0, 0, 0, "", "動画ファイルを走査中...", force=True)
                video_files = get_sorted_videos(self.cfg.video_dir)
                if self.max_videos is not None and self.max_videos > 0:
                    video_files = video_files[: self.max_videos]

                self.stats.total_videos = len(video_files)
                if self.stats.total_videos == 0:
                    self.on_log("⚠️ 対象フォルダ内に動画ファイルが見つかりませんでした。")
                    return self.stats

                self.on_log(
                    f"[Info] 計 {self.stats.total_videos} 件の動画を時系列順に検出しました。"
                )

                # 3. 初期選択された全ハードウェアの YOLO モデルをロード
                self._cache_root = get_writable_data_dir()
                loaded_workers: List[tuple[HardwareDevice, str, YoloDetector]] = []
                total_devs = len(self.hw_devices)

                for d_idx, hw_dev in enumerate(self.hw_devices, 1):
                    if self.stop_event.is_set():
                        return self.stats
                    tag = _short_device_tag(hw_dev)
                    self._emit_progress(
                        0.0,
                        0,
                        self.stats.total_videos,
                        "",
                        f"YOLOモデル準備中 ({d_idx}/{total_devs}: {hw_dev.label})...",
                        force=True,
                    )
                    try:
                        det = YoloDetector.load(
                            model_input=self.cfg.yolo_model,
                            hw_device=hw_dev,
                            openvino_precision=self.cfg.openvino_precision,
                            imgsz=self.cfg.yolo_imgsz,
                            cache_root=self._cache_root,
                            log_fn=self.on_log,
                        )
                        loaded_workers.append((hw_dev, tag, det))
                    except Exception as load_err:
                        self.on_log(
                            f"⚠️ デバイス '{hw_dev.label}' のロードに失敗したためスキップします: {load_err}"
                        )

                if not loaded_workers:
                    self.on_log("❌ 利用可能な推論デバイスの初期化にすべて失敗しました。")
                    return self.stats

                self.stats.active_devices = len(loaded_workers)
                dev_summary = " + ".join(
                    f"{tag}({det.device_arg})" for _, tag, det in loaded_workers
                )
                self.on_log(
                    f"[Info] 解析開始 | 並列デバイス({len(loaded_workers)}基): {dev_summary} "
                    f"| Base Conf: {adaptive.current_conf:.2f} "
                    f"| 静止除外: {'ON' if self.cfg.ignore_static_objects else 'OFF'} "
                    f"(人物保護: {'ON' if self.cfg.protect_static_person else 'OFF'}) "
                    f"| バッチ: {self.cfg.vlm_batch_size}枚 | AI待機キュー上限: {vlm_q_max}件"
                )

                # 4. 非同期 VLM 解析ワーカーを起動
                def _vlm_worker() -> None:
                    while True:
                        if not self._wait_if_paused():
                            break
                        try:
                            batch = vlm_queue.get(timeout=0.5)
                        except queue.Empty:
                            if self.stop_event.is_set():
                                break
                            continue

                        if batch is None:
                            vlm_queue.task_done()
                            break

                        try:
                            if self._wait_if_paused() and not self.stop_event.is_set():
                                self._process_vlm_batch(batch, adaptive)
                        except Exception as exc:
                            with self._stats_lock:
                                self.stats.vlm_errors += 1
                            self.on_log(f"❌ [VLMワーカー例外] {exc}")
                            self.on_debug(traceback.format_exc())
                        finally:
                            batch.clear()
                            batch = None
                            with self._metrics_lock:
                                self._vlm_queue_pending = max(0, self._vlm_queue_pending - 1)
                            vlm_queue.task_done()
                            self._emit_progress_snapshot(
                                phase_text="一時停止中" if self.is_paused else "解析中",
                                force=True,
                            )

                vlm_worker_thread = threading.Thread(
                    target=_vlm_worker, name="VlmWorker", daemon=True
                )
                vlm_worker_thread.start()

                def _enqueue_batch(items: List[VlmFramePayload]) -> None:
                    if not items:
                        return
                    payload_copy = list(items)
                    items.clear()
                    while not self.stop_event.is_set():
                        try:
                            vlm_queue.put(payload_copy, timeout=0.5)
                            with self._metrics_lock:
                                self._vlm_queue_pending += 1
                            return
                        except queue.Full:
                            continue

                self._enqueue_batch_fn = _enqueue_batch

                # 5. ワークスティーリング用動画キューを構築し初期ワーカー起動
                video_queue: "queue.Queue[tuple[int, str]]" = queue.Queue()
                for v_idx, vp in enumerate(video_files):
                    video_queue.put((v_idx, vp))
                self._video_queue = video_queue
                self._is_running_loop = True

                for hw_dev, dev_tag, det in loaded_workers:
                    self._launch_worker_thread(hw_dev, dev_tag, det)
                self._tune_opencv_threads()

                # 全ワーカー（動的追加されたワーカー含む）の完了を待機
                while True:
                    with self._workers_lock:
                        threads_now = [t for t, _, _ in self._active_workers.values()]
                        spawning = bool(self._spawning_keys)
                    if not threads_now and not spawning:
                        break
                    for t in threads_now:
                        t.join(timeout=0.3)

                self._is_running_loop = False

                # 6. VLM ワーカーの完了を待機
                if vlm_worker_thread is not None:
                    self._emit_progress_snapshot(
                        phase_text=(
                            "AI解析の完了を待機中..."
                            if not self.stop_event.is_set()
                            else "停止処理中..."
                        ),
                        force=True,
                    )
                    if self.stop_event.is_set():
                        while True:
                            try:
                                _ = vlm_queue.get_nowait()
                                vlm_queue.task_done()
                            except queue.Empty:
                                break
                        with self._metrics_lock:
                            self._vlm_queue_pending = 0
                    try:
                        vlm_queue.put(None, timeout=1.0)
                    except queue.Full:
                        pass
                    live_timeout = self._get_live_cfg().vlm_timeout_sec
                    vlm_worker_thread.join(timeout=live_timeout + 10)

                elapsed_total = max(
                    0.0, time.perf_counter() - self.stats.started_at - self._paused_total_sec
                )
                self.stats.active_elapsed_sec = elapsed_total
                avg_vlm_spf_str = (
                    f"{self.stats.vlm_total_sec / self.stats.vlm_frames_evaluated:.2f}秒/枚"
                    if self.stats.vlm_frames_evaluated > 0
                    else "--"
                )
                status_banner = (
                    "=== 処理を途中停止しました ==="
                    if self.stop_event.is_set()
                    else "=== すべての解析が正常終了しました ==="
                )
                self.on_log(
                    f"{status_banner} "
                    f"(実稼働: {elapsed_total:.1f}秒 | 最大並列: {self.stats.active_devices}基 "
                    f"| 動画: {self.stats.completed_videos}/{self.stats.total_videos}件 "
                    f"| スキャン: {self.stats.scanned_frames}枚 | 検知: {self.stats.triggered_frames}枚 "
                    f"| 静止除外: {self.stats.static_skipped_frames}枚 | VLM送信: {self.stats.vlm_batches_sent}回 "
                    f"(平均AI判定: {avg_vlm_spf_str}) | 異常判定: {self.stats.abnormal_events}回 "
                    f"| 保存画像: {self.stats.saved_images}枚)"
                )

        except Exception as fatal_err:
            self.on_log(f"❌ 解析パイプラインで致命的エラーが発生しました: {fatal_err}")
            self.on_debug(traceback.format_exc())
        finally:
            self._is_running_loop = False
            gc.collect()
            self.on_finish(self.stats, self.stop_event.is_set())

        return self.stats

    def _yolo_device_worker(
        self,
        hw_dev: HardwareDevice,
        dev_tag: str,
        detector: YoloDetector,
        worker_stop: threading.Event,
    ) -> None:
        """1ハードウェアデバイス担当の動画スキャンワーカー。"""
        video_queue = self._video_queue
        enqueue_batch = self._enqueue_batch_fn
        adaptive = self._adaptive
        if video_queue is None or enqueue_batch is None or adaptive is None:
            return

        with self._metrics_lock:
            self._per_dev_frame_times[dev_tag] = deque(maxlen=30)
            self._worker_in_video_ratio[dev_tag] = 0.0
            self._worker_current_video[dev_tag] = ""

        init_cfg = self._get_live_cfg()
        tracker = ObjectMotionTracker(
            min_move_dist_px=init_cfg.min_move_dist_px,
            track_ttl_sec=10.0,
            static_confirm_hits=2,
        )
        vlm_buffer: List[VlmFramePayload] = []
        last_collected_epoch: Optional[float] = None
        prev_gray = None
        prev_video_end_epoch: Optional[float] = None
        videos_by_this_worker = 0

        try:
            while not self.stop_event.is_set() and not worker_stop.is_set():
                if not self._wait_if_paused(worker_stop=worker_stop):
                    break

                try:
                    _v_idx, video_path = video_queue.get_nowait()
                except queue.Empty:
                    break

                live_cfg = self._get_live_cfg()
                rel_name = format_relative_video_label(video_path, live_cfg.video_dir)
                start_dt, _dt_src = parse_video_start_datetime(video_path)
                start_epoch = start_dt.timestamp()

                with self._metrics_lock:
                    self._worker_current_video[dev_tag] = rel_name
                    self._worker_in_video_ratio[dev_tag] = 0.0

                with self._workers_lock:
                    is_parallel_mode = len(self._active_workers) > 1

                if (
                    is_parallel_mode
                    or prev_video_end_epoch is None
                    or abs(start_epoch - prev_video_end_epoch) > live_cfg.event_gap_flush_sec
                ):
                    if vlm_buffer:
                        enqueue_batch(vlm_buffer)
                    prev_gray = None
                    tracker.reset()
                    last_collected_epoch = None

                high_freq_until_sec = -1.0
                video_had_trigger = False
                last_frame_epoch = start_epoch

                def _get_interval(curr_sec: float) -> float:
                    c = self._get_live_cfg()
                    if curr_sec < high_freq_until_sec:
                        return c.high_interval_sec
                    return c.normal_interval_sec

                try:
                    for frame, sec, frame_idx, total_f, _fps in iter_video_frames(
                        video_path=video_path,
                        get_interval_sec=_get_interval,
                        should_stop=self.stop_event.is_set,
                    ):
                        if not self._wait_if_paused():
                            break

                        live_cfg = self._get_live_cfg()
                        tracker.min_move_dist_px = live_cfg.min_move_dist_px

                        actual_dt = start_dt + timedelta(seconds=sec)
                        actual_epoch = actual_dt.timestamp()
                        last_frame_epoch = actual_epoch

                        t_infer0 = time.perf_counter()
                        motion_score, curr_gray, diff_mask = calc_frame_motion(prev_gray, frame)
                        prev_gray = curr_gray

                        with self._adaptive_lock:
                            curr_conf = adaptive.current_conf

                        det = detector.predict_frame(
                            frame=frame,
                            conf=curr_conf,
                            min_area_ratio=live_cfg.min_area_ratio,
                            target_classes=live_cfg.target_classes,
                            tracker=tracker,
                            timestamp_sec=actual_epoch,
                            motion_score=motion_score,
                            ignore_static_objects=live_cfg.ignore_static_objects,
                            protect_static_person=live_cfg.protect_static_person,
                            diff_mask=diff_mask,
                        )
                        infer_dt = max(1e-5, time.perf_counter() - t_infer0)

                        in_video_ratio = (
                            min(1.0, frame_idx / float(total_f)) if total_f > 0 else 0.0
                        )
                        with self._stats_lock:
                            self.stats.scanned_frames += 1
                        with self._metrics_lock:
                            if dev_tag in self._per_dev_frame_times:
                                self._per_dev_frame_times[dev_tag].append(infer_dt)
                            self._worker_in_video_ratio[dev_tag] = in_video_ratio

                        self._emit_progress_snapshot(
                            phase_text="一時停止中" if self.is_paused else "解析中"
                        )

                        if det.should_trigger:
                            high_freq_until_sec = max(
                                high_freq_until_sec,
                                sec + live_cfg.tracking_duration_sec,
                            )

                            if (
                                vlm_buffer
                                and last_collected_epoch is not None
                                and (actual_epoch - last_collected_epoch)
                                >= live_cfg.event_gap_flush_sec
                            ):
                                enqueue_batch(vlm_buffer)

                            if (
                                last_collected_epoch is None
                                or (actual_epoch - last_collected_epoch)
                                >= live_cfg.min_collect_interval_sec
                            ):
                                last_collected_epoch = actual_epoch
                                video_had_trigger = True
                                with self._stats_lock:
                                    self.stats.triggered_frames += 1

                                actual_time_str = actual_dt.strftime("%Y-%m-%d %H:%M:%S")
                                trigger_full = (
                                    f"{det.trigger_desc} | 動き:{motion_score:.4f}"
                                )
                                vlm_buffer.append(
                                    VlmFramePayload.from_bgr_frame(
                                        frame=frame,
                                        video_path=video_path,
                                        rel_video_name=rel_name,
                                        sec=sec,
                                        actual_time_str=actual_time_str,
                                        has_person=det.has_person,
                                        impact_score=det.impact_score,
                                        trigger_reason=trigger_full,
                                        max_img_size=live_cfg.max_img_size,
                                    )
                                )
                                self.on_log(
                                    f"🎯 [検知/{dev_tag}] {rel_name} ({sec:.1f}s / {actual_time_str}) -> {trigger_full}"
                                )

                                if len(vlm_buffer) >= live_cfg.vlm_batch_size:
                                    enqueue_batch(vlm_buffer)

                        elif det.skipped_as_static:
                            with self._stats_lock:
                                self.stats.static_skipped_frames += 1
                            self.on_debug(
                                f"[静止スキップ/{dev_tag}] {rel_name} ({sec:.1f}s): {det.trigger_desc}"
                            )

                except IOError as io_err:
                    self.on_log(f"⚠️ 動画読み込みスキップ ({dev_tag}): {io_err}")
                except Exception as video_err:
                    self.on_log(
                        f"⚠️ 動画処理中にエラー ({dev_tag} / {rel_name}): {video_err}"
                    )
                    self.on_debug(traceback.format_exc())

                prev_video_end_epoch = last_frame_epoch
                videos_by_this_worker += 1

                if (is_parallel_mode or worker_stop.is_set()) and vlm_buffer and not self.stop_event.is_set():
                    enqueue_batch(vlm_buffer)

                if not self.stop_event.is_set():
                    with self._stats_lock:
                        self.stats.completed_videos += 1
                with self._metrics_lock:
                    self._worker_in_video_ratio[dev_tag] = 0.0

                if not video_had_trigger:
                    with self._adaptive_lock:
                        msg = adaptive.on_video_finished_without_trigger()
                    if msg:
                        self.on_log(msg)

                if videos_by_this_worker % 100 == 0:
                    gc.collect()

                self._emit_progress_snapshot(
                    phase_text="一時停止中" if self.is_paused else "解析中"
                )
                video_queue.task_done()

            # ワーカー終了時の残存バッファ送信
            if vlm_buffer and not self.stop_event.is_set():
                self.on_log(
                    f"[Info] ({dev_tag}) 残り {len(vlm_buffer)} 枚のフレームを VLM 解析へ送信します。"
                )
                enqueue_batch(vlm_buffer)
            else:
                vlm_buffer.clear()

            if worker_stop.is_set() and not self.stop_event.is_set():
                self.on_log(f"✅ [デバイス動的離脱完了] {dev_tag} ワーカーを安全に終了しメモリを解放しました。")
        finally:
            detector.release()
            with self._metrics_lock:
                self._per_dev_frame_times.pop(dev_tag, None)
                self._worker_in_video_ratio.pop(dev_tag, None)
                self._worker_current_video.pop(dev_tag, None)
            with self._workers_lock:
                self._active_workers.pop(hw_dev.key, None)
            self._tune_opencv_threads()

    def _process_vlm_batch(
        self,
        batch_items: List[VlmFramePayload],
        adaptive: AdaptiveThresholdController,
    ) -> None:
        """1バッチを LM Studio へ送信し、結果パース・画像保存・CSV記録を行う。"""
        live_cfg = self._get_live_cfg()
        batch_items.sort(key=lambda x: (x.actual_time_str, x.video_path, x.sec))
        with self._stats_lock:
            self.stats.vlm_batches_sent += 1
            batch_no = self.stats.vlm_batches_sent

        self.on_log(
            f"🚀 [VLM送信 #{batch_no}] {len(batch_items)} 枚を {live_cfg.lm_model} へ送信中... "
            f"({batch_items[0].actual_time_str} ～ {batch_items[-1].actual_time_str})"
        )

        parsed, err_msg, elapsed = analyze_frames_batch(
            batch_items=batch_items,
            raw_url=live_cfg.lm_url,
            model_id=live_cfg.lm_model,
            prompt_text=live_cfg.prompt_text,
            max_tokens=live_cfg.max_tokens,
            max_img_size=live_cfg.max_img_size,
            timeout=float(live_cfg.vlm_timeout_sec),
            disable_thinking=live_cfg.disable_thinking,
        )

        if err_msg or parsed is None:
            with self._stats_lock:
                self.stats.vlm_errors += 1
            self.on_log(f"❌ [VLMエラー #{batch_no}] ({elapsed:.1f}s): {err_msg}")
            return

        batch_len = len(batch_items)
        spf = elapsed / float(max(1, batch_len))
        with self._stats_lock:
            self.stats.vlm_frames_evaluated += batch_len
            self.stats.vlm_total_sec += elapsed
        with self._metrics_lock:
            self._vlm_spf_samples.append(spf)
            self._vlm_last_batch_sec = elapsed
            self._vlm_last_batch_frames = batch_len

        self.on_log(
            f"--- AI解析結果 #{batch_no} ({elapsed:.1f}s / {spf:.2f}秒/枚) ---\n"
            f"{parsed.clean_text}\n"
            f"--------------------------------"
        )

        with self._adaptive_lock:
            adapt_msg = adaptive.on_vlm_result(parsed.is_abnormal)
        if adapt_msg:
            self.on_log(adapt_msg)

        saved_indices = set()
        if parsed.is_abnormal:
            with self._stats_lock:
                self.stats.abnormal_events += 1
            for idx in parsed.abnormal_indices:
                item = batch_items[idx - 1]
                saved_path = self._save_frame_unique(item, prefix="ABNORMAL", frame_no=idx)
                if saved_path is not None:
                    saved_indices.add(idx)
                    with self._stats_lock:
                        self.stats.saved_images += 1
                    self.on_log(
                        f"  └ 💾 [異常保存] 画像#{idx:02d} -> {saved_path.name} ({parsed.summary})"
                    )
                    self._append_csv_log(
                        item=item,
                        event_type="ABNORMAL",
                        saved_filename=saved_path.name,
                        ai_judge="異常あり",
                        ai_summary=parsed.summary,
                        ai_raw=parsed.clean_text,
                    )
                    self.on_image_saved(saved_path)
        else:
            self.on_log(f"  └ ℹ️ AI判定: 異常なし ({parsed.summary})")

        if live_cfg.save_person_on_normal:
            for idx, item in enumerate(batch_items, 1):
                if item.has_person and idx not in saved_indices:
                    saved_path = self._save_frame_unique(item, prefix="PERSON", frame_no=idx)
                    if saved_path is not None:
                        with self._stats_lock:
                            self.stats.saved_images += 1
                        self.on_log(f"  └ 👤 [人物補完保存] 画像#{idx:02d} -> {saved_path.name}")
                        self._append_csv_log(
                            item=item,
                            event_type="PERSON",
                            saved_filename=saved_path.name,
                            ai_judge="異常なし",
                            ai_summary=parsed.summary,
                            ai_raw=parsed.clean_text,
                        )
                        self.on_image_saved(saved_path)

    def _save_frame_unique(
        self, item: VlmFramePayload, prefix: str, frame_no: int
    ) -> Optional[Path]:
        """日本語パス対応・ファイル名衝突防止付きで画像を保存し Path を返す。"""
        dt_part = item.actual_time_str.replace("-", "").replace(":", "").replace(" ", "_")
        base_name = f"{prefix}_{dt_part}_{item.sec:05.1f}s_f{frame_no:02d}"
        save_dir = Path(self.cfg.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        candidate = save_dir / f"{base_name}.jpg"
        counter = 2
        while candidate.exists():
            candidate = save_dir / f"{base_name}_{counter}.jpg"
            counter += 1

        try:
            if item.jpeg_full_bytes is not None:
                candidate.write_bytes(item.jpeg_full_bytes)
                return candidate
            if item.frame is not None:
                ok = save_image_safe(candidate, item.frame, quality=90)
                if not ok:
                    self.on_log(f"⚠️ 画像エンコード失敗: {candidate.name}")
                    return None
                return candidate
            return None
        except Exception as exc:
            self.on_log(f"❌ 画像保存エラー ({candidate}): {exc}")
            return None

    def _append_csv_log(
        self,
        item: VlmFramePayload,
        event_type: str,
        saved_filename: str,
        ai_judge: str,
        ai_summary: str,
        ai_raw: str,
    ) -> None:
        """検知イベントを UTF-8 (BOM付き) CSV に安全追記する。"""
        csv_path = os.path.join(self.cfg.save_dir, "detection_log.csv")
        with self._csv_lock:
            file_exists = os.path.exists(csv_path)
            with open(csv_path, mode="a", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(
                        [
                            "実際の撮影日時",
                            "動画ファイルパス",
                            "動画内位置(秒)",
                            "イベント種別",
                            "保存画像ファイル名",
                            "検知トリガー詳細",
                            "AI判定",
                            "AI概要",
                            "AI応答全文",
                        ]
                    )
                writer.writerow(
                    [
                        item.actual_time_str,
                        item.video_path,
                        f"{item.sec:.1f}",
                        event_type,
                        saved_filename,
                        item.trigger_reason,
                        ai_judge,
                        ai_summary,
                        " ".join(ai_raw.split()),
                    ]
                )

    def _emit_progress_snapshot(self, phase_text: str, force: bool = False) -> None:
        """全並列ワーカーの現在状況を集約して進捗スナップショットを送信する。"""
        with self._stats_lock:
            completed = self.stats.completed_videos
            total = self.stats.total_videos
        with self._metrics_lock:
            in_flight = sum(self._worker_in_video_ratio.values())
            active_names = [
                f"{tag}:{os.path.basename(nm)}"
                for tag, nm in self._worker_current_video.items()
                if nm
            ]
        ratio = (completed + in_flight) / float(max(1, total)) if total > 0 else 0.0
        label = " / ".join(active_names[:3])
        self._emit_progress(
            ratio=min(1.0, ratio),
            completed=completed,
            total=total,
            current_label=label,
            phase_text=phase_text,
            force=force,
        )

    def _emit_progress(
        self,
        ratio: float,
        completed: int,
        total: int,
        current_label: str,
        phase_text: str,
        force: bool = False,
    ) -> None:
        """GUI 負荷を抑えるため 0.2 秒間隔で進捗通知をスロットリングする。"""
        now = time.perf_counter()
        if not force and (now - self._last_progress_emit) < 0.2:
            return
        self._last_progress_emit = now

        with self._metrics_lock:
            paused_now = (
                (now - self._pause_started_at)
                if self._pause_started_at is not None
                else 0.0
            )
            paused_sum = self._paused_total_sec + max(0.0, paused_now)

            per_dev_fps: Dict[str, float] = {}
            for tag, dq in self._per_dev_frame_times.items():
                if dq:
                    avg_dt = sum(dq) / float(len(dq))
                    if avg_dt > 0:
                        per_dev_fps[tag] = 1.0 / avg_dt

            if per_dev_fps:
                yolo_fps_ma: Optional[float] = sum(per_dev_fps.values())
                yolo_ms_ma: Optional[float] = (
                    1000.0 / yolo_fps_ma if yolo_fps_ma > 0 else None
                )
            else:
                yolo_fps_ma = None
                yolo_ms_ma = None

            if self._vlm_spf_samples:
                vlm_spf_ma: Optional[float] = sum(self._vlm_spf_samples) / float(
                    len(self._vlm_spf_samples)
                )
            else:
                vlm_spf_ma = None
            vlm_last_sec = self._vlm_last_batch_sec
            vlm_last_frames = self._vlm_last_batch_frames
            vlm_pending = self._vlm_queue_pending

        eta_text = ""
        if self.is_paused:
            eta_text = "一時停止中"
        elif ratio > 0.01 and self.stats.started_at > 0:
            active_elapsed = max(0.01, now - self.stats.started_at - paused_sum)
            rem = max(0.0, active_elapsed * (1.0 - ratio) / ratio)
            if rem >= 3600:
                eta_text = f"残り約 {int(rem // 3600)}時間{int((rem % 3600) // 60)}分"
            elif rem >= 60:
                eta_text = f"残り約 {int(rem // 60)}分{int(rem % 60)}秒"
            else:
                eta_text = f"残り約 {int(rem)}秒"

        with self._stats_lock:
            abn = self.stats.abnormal_events
            saved = self.stats.saved_images

        self.on_progress(
            ProgressSnapshot(
                ratio=max(0.0, min(1.0, ratio)),
                completed_videos=completed,
                total_videos=total,
                current_video_label=current_label,
                phase_text=phase_text,
                eta_text=eta_text,
                is_paused=self.is_paused,
                yolo_fps_ma=yolo_fps_ma,
                yolo_ms_ma=yolo_ms_ma,
                per_device_fps=per_dev_fps,
                vlm_sec_per_frame_ma=vlm_spf_ma,
                vlm_last_batch_sec=vlm_last_sec,
                vlm_last_batch_frames=vlm_last_frames,
                vlm_queue_pending=vlm_pending,
                vlm_queue_max=max(4, int(self.cfg.vlm_queue_max_size)),
                abnormal_events=abn,
                saved_images=saved,
            )
        )
