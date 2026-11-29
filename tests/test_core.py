"""コアモジュールの自動単体テスト (pytest)。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import numpy as np

from surveillance_monitor.config import AppConfig, load_config, save_config
from surveillance_monitor.constants import ALL_COCO_CLASSES
from surveillance_monitor.detector import (
    AdaptiveThresholdController,
    DetectedObject,
    ObjectMotionTracker,
    calc_frame_motion,
    calc_iou,
    calc_roi_motion_ratio,
)
from surveillance_monitor.system_utils import save_image_safe
from surveillance_monitor.video_utils import parse_video_start_datetime
from surveillance_monitor.vlm_client import (
    is_likely_embedding_model,
    normalize_lm_endpoints,
    parse_vlm_response,
)


def test_coco_classes_complete():
    assert len(ALL_COCO_CLASSES) == 80
    assert len(set(ALL_COCO_CLASSES)) == 80
    assert "person" in ALL_COCO_CLASSES
    assert "car" in ALL_COCO_CLASSES


def test_config_roundtrip_and_validation(tmp_path: Path):
    video_dir = tmp_path / "動画テスト"
    save_dir = tmp_path / "保存先テスト"
    video_dir.mkdir()

    cfg = AppConfig(video_dir=str(video_dir), save_dir=str(save_dir), base_yolo_conf=0.45)
    ok, msg = cfg.validate_for_run()
    assert ok, msg

    cfg_path = tmp_path / "config.json"
    assert save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.video_dir == str(video_dir)
    assert loaded.base_yolo_conf == 0.45

    bad = AppConfig(video_dir="未指定", save_dir="未指定")
    ok_bad, _ = bad.validate_for_run()
    assert not ok_bad


def test_save_image_safe_japanese_path(tmp_path: Path):
    jp_path = tmp_path / "日本語フォルダ" / "異常_20261124_001.jpg"
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[20:80, 40:120] = (0, 255, 0)
    assert save_image_safe(jp_path, img)
    assert jp_path.is_file()
    assert jp_path.stat().st_size > 500


def test_parse_video_start_datetime_formats():
    dt1, src1 = parse_video_start_datetime(r"C:\testdata\20261124\08\15.mp4")
    assert src1 == "path"
    assert dt1 == datetime(2026, 11, 24, 8, 15, 0)

    dt2, src2 = parse_video_start_datetime(r"C:\testdata\20261124\23\59.MP4")
    assert src2 == "path"
    assert dt2 == datetime(2026, 11, 24, 23, 59, 0)

    dt3, src3 = parse_video_start_datetime(r"C:\cams\ch01_2026-11-24_14-30-25.mkv")
    assert src3 == "filename"
    assert dt3 == datetime(2026, 11, 24, 14, 30, 25)


def test_normalize_lm_endpoints_and_embedding_filter():
    assert normalize_lm_endpoints("http://localhost:1234") == (
        "http://localhost:1234/v1/chat/completions",
        "http://localhost:1234/v1/models",
    )
    assert normalize_lm_endpoints("http://localhost:1234/v1/") == (
        "http://localhost:1234/v1/chat/completions",
        "http://localhost:1234/v1/models",
    )
    assert normalize_lm_endpoints("http://localhost:1234/v1/chat/completions") == (
        "http://localhost:1234/v1/chat/completions",
        "http://localhost:1234/v1/models",
    )
    assert is_likely_embedding_model("text-embedding-nomic-embed-text-v1.5")
    assert not is_likely_embedding_model("google/gemma-4-e4b")


def test_parse_vlm_response_handles_thinking_and_markdown():
    # 思考ブロック内に「異常あり」があっても最終結論「異常なし」を正しく判定
    raw_normal = (
        "<think>ここで【判定】: 異常ありとすべきか検討したが単なる駐車車両のみ。</think>\n"
        "**【判定】**：異常なし\n"
        "**【異常フレーム】**：なし\n"
        "**【概要】**：駐車中の車のみで不審な動きはなし。"
    )
    res_n = parse_vlm_response(raw_normal, batch_len=5)
    assert not res_n.is_abnormal
    assert res_n.abnormal_indices == []
    assert "駐車中" in res_n.summary

    # Gemma 4 思考チャネル＋重複番号・範囲外番号の安全処理
    raw_abn = (
        "<|channel>thought\n人物が門扉を乗り越えている。<channel|>\n"
        "**【判定】**: 異常あり\n"
        "【異常フレーム】：3, 1, 3, 99\n"
        "【概要】: 不審な人物が敷地内へ侵入している。"
    )
    res_a = parse_vlm_response(raw_abn, batch_len=5)
    assert res_a.is_abnormal
    assert res_a.abnormal_indices == [1, 3]
    assert "侵入" in res_a.summary


def test_multi_object_static_tracker():
    tracker = ObjectMotionTracker(min_move_dist_px=15.0, track_ttl_sec=10.0, static_confirm_hits=2)

    def _veh(cls_name, x1, y1, x2, y2):
        return DetectedObject(
            class_id=2 if cls_name == "car" else 7,
            class_name=cls_name,
            conf=0.8,
            bbox=(x1, y1, x2, y2),
            cx=(x1 + x2) / 2.0,
            cy=(y1 + y2) / 2.0,
            area_ratio=0.05,
            is_person=False,
        )

    # 初回フレーム: 駐車車A (静止登録) と 駐車車B (静止登録)
    f1 = [_veh("car", 100, 100, 220, 200), _veh("car", 400, 300, 520, 400)]
    tracker.update(f1, timestamp_sec=100.0)
    assert f1[0].is_moving is False
    assert f1[1].is_moving is False

    # 2フレーム目: 駐車車Aが truck にクラス揺らぎ（同位置）、車Bは大きく移動、新車Cが進入
    f2 = [
        _veh("truck", 101, 100, 221, 200),
        _veh("car", 460, 300, 580, 400),
        _veh("car", 700, 100, 820, 200),
    ]
    tracker.update(f2, timestamp_sec=101.0)
    assert f2[0].is_moving is False  # car -> truck クラス揺らぎでも静止維持
    assert f2[1].is_moving is True   # 移動を正確に検知
    assert f2[2].is_moving is True   # 途中からの新規出現を検知


def test_adaptive_threshold_no_blindness():
    # OFF のときは基準値を勝手に +0.10 しない
    off_ctrl = AdaptiveThresholdController(base_conf=0.50, enabled=False)
    assert off_ctrl.current_conf == 0.50
    assert off_ctrl.on_vlm_result(False) is None
    assert off_ctrl.current_conf == 0.50

    # ON のときは上限付きで上がり、未検知動画が続くと自動回復
    on_ctrl = AdaptiveThresholdController(base_conf=0.50, enabled=True)
    assert on_ctrl.current_conf == 0.50
    for _ in range(10):
        on_ctrl.on_vlm_result(False)
    assert on_ctrl.current_conf <= 0.65
    raised = on_ctrl.current_conf
    for _ in range(3):
        on_ctrl.on_video_finished_without_trigger()
    assert on_ctrl.current_conf < raised


def test_calc_iou_and_motion():
    assert calc_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert calc_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0

    black = np.zeros((360, 640, 3), dtype=np.uint8)
    s0, g0, m0 = calc_frame_motion(None, black)
    assert s0 == 0.0 and m0 is None
    s1, g1, m1 = calc_frame_motion(g0, black)
    assert s1 == 0.0 and m1 is not None
    assert calc_roi_motion_ratio(m1, (200, 100, 400, 200), black.shape) == 0.0

    moved = black.copy()
    moved[100:200, 200:400] = 255
    s2, _, m2 = calc_frame_motion(g1, moved)
    assert s2 > 0.05
    # 動き領域の ROI は高い変化率、無関係な左上隅の ROI は 0.0
    assert (calc_roi_motion_ratio(m2, (200, 100, 400, 200), moved.shape) or 0.0) > 0.5
    assert (calc_roi_motion_ratio(m2, (0, 0, 60, 40), moved.shape) or 0.0) == 0.0


def test_auto_tuner_sampling_and_tooltips_coverage():
    from surveillance_monitor.auto_tuner import (
        AutoTuneBenchmarkSummary,
        _ITEM_METADATA,
        _compute_rule_based_recommendations,
        _pick_evenly_spaced_videos,
    )
    from surveillance_monitor.system_utils import HardwareDevice
    from surveillance_monitor.tooltips import SETTING_TOOLTIPS

    # すべての自動チューニング対象項目にツールチップ解説が存在すること
    for key, _cat, _lbl in _ITEM_METADATA:
        assert key in SETTING_TOOLTIPS, f"Missing tooltip for {key}"
        assert len(SETTING_TOOLTIPS[key]) >= 20

    # 均等サンプリング検証
    files = [f"v_{i:04d}.mp4" for i in range(1437)]
    picked = _pick_evenly_spaced_videos(files, max_count=4)
    assert len(picked) == 4
    assert picked[0] == "v_0000.mp4"
    assert picked[-1] == "v_1436.mp4"

    # ルールベース推奨が全20項目を生成し整合性を満たすこと
    npu = HardwareDevice("ov_npu", "Intel NPU (OpenVINO)", "openvino", "npu", True, "AI Boost")
    cuda = HardwareDevice("cuda", "NVIDIA dGPU", "pytorch", "cuda:0", True, "8GB")
    bench = AutoTuneBenchmarkSummary(
        cpu_cores=16,
        ram_total_gb=16.0,
        ram_avail_gb=6.0,
        vram_used_mb=4800,
        vram_total_mb=8151,
        total_videos=1437,
        sampled_videos=4,
        video_width=1920,
        video_height=1080,
        video_fps=20.0,
        avg_video_duration_sec=60.0,
        yolo_bench_device=npu.label,
        yolo_bench_fps=72.0,
        yolo_bench_ms=13.9,
        yolo_bench_frames=16,
        static_object_ratio=0.9,
        avg_box_area_ratio=0.025,
        avg_box_conf=0.72,
        avg_motion_score=0.002,
        vlm_bench_sec_per_frame=0.65,
        vlm_bench_batch_sec=1.95,
        vlm_bench_frames=3,
        vlm_bench_ok=True,
        vlm_bench_note="ok",
        source_desc="test",
        elapsed_sec=5.0,
    )
    rec, reasons = _compute_rule_based_recommendations(AppConfig(), bench, [cuda, npu], npu)
    for key, _, _ in _ITEM_METADATA:
        assert key in rec, f"Missing rec for {key}"
        assert key in reasons and reasons[key], f"Missing reason for {key}"
    assert "ov_npu" in rec["selected_device_keys"]
    assert "cuda" in rec["selected_device_keys"]  # 空きVRAM 3351MB >= 2000MB で並列推奨
    assert rec["vlm_batch_size"] >= 10
    assert rec["vlm_queue_max_size"] >= 50
    assert rec["high_interval_sec"] <= rec["normal_interval_sec"]
    assert rec["disable_thinking"] is True


def test_compressed_vlm_frame_payload():
    from surveillance_monitor.vlm_client import VlmFramePayload

    img = np.full((1080, 1920, 3), 120, dtype=np.uint8)
    img[200:600, 400:1200] = (40, 200, 80)
    payload = VlmFramePayload.from_bgr_frame(
        frame=img,
        video_path="a.mp4",
        rel_video_name="a.mp4",
        sec=1.5,
        actual_time_str="2026-11-24 08:00:01",
        has_person=True,
        impact_score=0.5,
        trigger_reason="person",
        max_img_size=800,
    )
    assert payload.frame is None  # 生6MB配列を解放済み
    assert payload.jpeg_full_bytes is not None and len(payload.jpeg_full_bytes) > 1000
    assert payload.jpeg_vlm_bytes is not None and len(payload.jpeg_vlm_bytes) < len(payload.jpeg_full_bytes)


def test_yolo26_full_lineup_and_detector_class_resolution(tmp_path: Path):
    from surveillance_monitor.constants import DEFAULT_YOLO_MODELS
    from surveillance_monitor.detector import YoloDetector, _resolve_model_source

    for name in ("yolo26n.pt", "yolo26s.pt", "yolo26m.pt", "yolo26l.pt", "yolo26x.pt"):
        assert name in DEFAULT_YOLO_MODELS

    # 読み取り専用配置想定でも書き込み可能な cache_root/models/ へ解決されること
    resolved = _resolve_model_source("yolo26x.pt", tmp_path / "readonly_app", tmp_path / "writable", lambda _m: None)
    assert Path(resolved).parent == tmp_path / "writable" / "models"
    assert Path(resolved).name == "yolo26x.pt"

    # クラス名->ID解決とカスタムクラス混在時フォールバック
    class _DummyModel:
        names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle"}

    det = YoloDetector(_DummyModel(), "openvino", "npu", "NPU", 640)
    assert det._resolve_target_class_ids(["person", "car"]) == [0, 2]
    assert det._resolve_target_class_ids(["person", "custom_intruder"]) is None
    assert det._resolve_target_class_ids([]) is None


def test_adaptive_controller_runtime_update():
    ctrl = AdaptiveThresholdController(base_conf=0.45, enabled=True)
    for _ in range(6):
        ctrl.on_vlm_result(False)
    assert ctrl.current_conf > 0.45

    # 実行中に OFF へ変更すると即座に新 base_conf へ復帰
    ctrl.update_settings(base_conf=0.40, enabled=False)
    assert ctrl.enabled is False
    assert ctrl.current_conf == 0.40

    # 実行中に ON へ変更し base_conf を上げると current_conf も安全にクランプ
    ctrl.update_settings(base_conf=0.55, enabled=True)
    assert ctrl.enabled is True
    assert ctrl.current_conf == 0.55
    assert ctrl.max_conf == 0.70


def test_pipeline_pause_resume_and_live_config_hot_reload(tmp_path: Path):
    from surveillance_monitor.pipeline import AnalysisPipeline
    from surveillance_monitor.system_utils import HardwareDevice

    vdir = tmp_path / "v"
    sdir = tmp_path / "s"
    vdir.mkdir()
    sdir.mkdir()

    cfg = AppConfig(
        video_dir=str(vdir),
        save_dir=str(sdir),
        yolo_model="yolo26s.pt",
        yolo_imgsz=640,
        base_yolo_conf=0.50,
        vlm_batch_size=10,
        vlm_queue_max_size=50,
        ignore_static_objects=True,
    )
    hw = HardwareDevice("ov_npu", "Intel NPU", "openvino", "npu", True, "NPU")
    logs = []
    pipe = AnalysisPipeline(config=cfg, hw_device=hw, on_log=logs.append)

    # 一時停止 -> 再開 -> 一時停止中停止の状態遷移
    assert pipe.is_paused is False
    pipe.pause()
    assert pipe.is_paused is True
    pipe.resume()
    assert pipe.is_paused is False
    pipe.pause()
    pipe.request_stop()
    assert pipe.stop_event.is_set() is True
    assert pipe.is_paused is False

    # 実行中ホットリロード: 変更可能項目は反映され、ロック対象項目は維持されること
    updated = AppConfig(
        video_dir=str(tmp_path / "other_v"),   # ロック対象（反映されない）
        save_dir=str(tmp_path / "other_s"),    # ロック対象（反映されない）
        yolo_model="yolo26x.pt",               # ロック対象（反映されない）
        yolo_imgsz=960,                        # ロック対象（反映されない）
        vlm_queue_max_size=100,                # ロック対象（反映されない）
        base_yolo_conf=0.38,                   # ホットリロード対象
        vlm_batch_size=6,                      # ホットリロード対象
        ignore_static_objects=False,           # ホットリロード対象
        target_classes=["person"],             # ホットリロード対象
    )
    changed = pipe.update_live_config(updated)
    assert "初期信頼度閾値" in changed
    assert "1回最大バッチ枚数" in changed
    assert "静止物体フィルタ" in changed
    assert "検出対象クラス" in changed
    assert pipe.cfg.base_yolo_conf == 0.38
    assert pipe.cfg.vlm_batch_size == 6
    assert pipe.cfg.ignore_static_objects is False
    assert pipe.cfg.target_classes == ["person"]
    # ロック対象は元のまま保護されていること
    assert pipe.cfg.video_dir == str(vdir)
    assert pipe.cfg.save_dir == str(sdir)
    assert pipe.cfg.yolo_model == "yolo26s.pt"
    assert pipe.cfg.yolo_imgsz == 640
    assert pipe.cfg.vlm_queue_max_size == 50


def test_auto_tuner_yolo26m_preservation_and_low_ram_cap():
    from surveillance_monitor.auto_tuner import (
        AutoTuneBenchmarkSummary,
        _compute_rule_based_recommendations,
    )
    from surveillance_monitor.system_utils import HardwareDevice

    npu = HardwareDevice("ov_npu", "Intel NPU", "openvino", "npu", True, "NPU")
    bench = AutoTuneBenchmarkSummary(
        cpu_cores=8,
        ram_total_gb=8.0,
        ram_avail_gb=2.0,
        vram_used_mb=None,
        vram_total_mb=None,
        total_videos=100,
        sampled_videos=4,
        video_width=1920,
        video_height=1080,
        video_fps=20.0,
        avg_video_duration_sec=60.0,
        yolo_bench_device=npu.label,
        yolo_bench_fps=32.0,
        yolo_bench_ms=31.2,
        yolo_bench_frames=16,
        static_object_ratio=0.5,
        avg_box_area_ratio=0.02,
        avg_box_conf=0.70,
        avg_motion_score=0.002,
        vlm_bench_sec_per_frame=1.0,
        vlm_bench_batch_sec=3.0,
        vlm_bench_frames=3,
        vlm_bench_ok=True,
        vlm_bench_note="ok",
        source_desc="test",
        elapsed_sec=3.0,
    )
    rec, _ = _compute_rule_based_recommendations(AppConfig(yolo_model="yolo26m.pt"), bench, [npu], npu)
    assert rec["yolo_model"] == "yolo26m.pt"  # 高速なら選択済み yolo26m.pt を維持
    assert rec["vlm_queue_max_size"] == 30    # 8GB RAM 環境では省メモリ上限 30 件
    assert rec["vlm_batch_size"] <= 8         # 8GB RAM 環境ではバッチ上限 8 枚


def test_runtime_manager_and_data_dir_override(tmp_path: Path, monkeypatch):
    from surveillance_monitor.runtime_manager import (
        _read_dist_version_from_site_packages,
        get_backend_status,
    )
    from surveillance_monitor.system_utils import get_writable_data_dir

    # SURVEILLANCE_DATA_DIR 優先解決の検証
    custom_data = tmp_path / "portable_data"
    monkeypatch.setenv("SURVEILLANCE_DATA_DIR", str(custom_data))
    assert get_writable_data_dir() == custom_data
    assert custom_data.is_dir()

    # 空 venv の判定（venv_ready=False, missing_core_packages が埋まること）
    empty_venv = tmp_path / "empty_venv"
    st_empty = get_backend_status(venv_dir=empty_venv)
    assert st_empty.venv_ready is False
    assert "torch" in st_empty.missing_core_packages
    assert st_empty.openvino_installed is False
    assert st_empty.cuda_installed is False

    # dist-info 直接スキャンの検証（CPU版 vs CUDA版 / OpenVINO有無）
    fake_sp = tmp_path / "fake_venv" / "Lib" / "site-packages"
    fake_sp.mkdir(parents=True)
    (fake_sp / "torch-2.11.0+cu128.dist-info").mkdir()
    (fake_sp / "openvino-2026.4.1.dist-info").mkdir()
    (fake_sp / "opencv_python-5.1.0.dist-info").mkdir()
    assert _read_dist_version_from_site_packages(fake_sp, "torch") == "2.11.0+cu128"
    assert _read_dist_version_from_site_packages(fake_sp, "openvino") == "2026.4.1"
    assert _read_dist_version_from_site_packages(fake_sp, "opencv-python") == "5.1.0"


def test_cuda_auto_selection_matrix():
    from surveillance_monitor.runtime_manager import (
        _cuda_install_fallback_plans,
        select_optimal_cuda_plan,
    )

    # 1. RTX 5060 (Blackwell CC 12.0) + Driver 621.40 -> CUDA 13.2 (cu132)
    p5060 = select_optimal_cuda_plan("NVIDIA GeForce RTX 5060 Laptop GPU", "621.40", "12.0")
    assert p5060.tag == "cu132"
    assert [p.tag for p in _cuda_install_fallback_plans(p5060)] == ["cu132", "cu130", "cu128"]

    # 2. RTX 4070 (Ada CC 8.9) + Driver 582.10 -> CUDA 13.0 (cu130)
    p4070 = select_optimal_cuda_plan("NVIDIA GeForce RTX 4070", "582.10", "8.9")
    assert p4070.tag == "cu130"
    assert [p.tag for p in _cuda_install_fallback_plans(p4070)] == ["cu130", "cu128"]

    # 3. RTX 3060 (Ampere CC 8.6) + 旧ドライバ 566.36 (<580) -> CUDA 12.8 (cu128)
    p3060_old = select_optimal_cuda_plan("NVIDIA GeForce RTX 3060", "566.36", "8.6")
    assert p3060_old.tag == "cu128"

    # 4. GTX 1080 (Pascal CC 6.1) + 新ドライバ 600.00 -> CUDA 13 非対応のため CUDA 12.8
    p1080 = select_optimal_cuda_plan("NVIDIA GeForce GTX 1080", "600.00", "6.1")
    assert p1080.tag == "cu128"

    # 5. GTX 1660 (Turing CC 7.5) + Driver 596.00 -> CUDA 13.2 (Turing は 13 対応)
    p1660 = select_optimal_cuda_plan("NVIDIA GeForce GTX 1660", "596.00", "7.5")
    assert p1660.tag == "cu132"

    # 6. compute_cap 取得不可環境での GTX 1070 名前フォールバック -> CUDA 12.8
    p1070_name = select_optimal_cuda_plan("NVIDIA GeForce GTX 1070", "600.00", None)
    assert p1070_name.tag == "cu128"





