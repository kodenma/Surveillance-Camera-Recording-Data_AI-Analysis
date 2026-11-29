"""実動画サンプリング＆実測ベンチマークに基づく AI 詳細自動最適化エンジン。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np
import psutil

from .config import AppConfig
from .constants import OPENVINO_PRECISION_OPTIONS
from .detector import YoloDetector, calc_frame_motion
from .system_utils import (
    HardwareDevice,
    get_nvidia_vram_usage,
    get_writable_data_dir,
)
from .video_utils import (
    format_relative_video_label,
    get_sorted_videos,
    parse_video_start_datetime,
    probe_video_metadata,
)
from .vlm_client import (
    VlmFramePayload,
    _RE_GEMMA_THOUGHT,
    _RE_THINK_TAG,
    _post_chat_with_thinking_fallback,
    analyze_frames_batch,
    normalize_lm_endpoints,
)


@dataclass
class AutoTuneBenchmarkSummary:
    """実機ミニベンチマークの計測結果サマリー。"""

    cpu_cores: int
    ram_total_gb: float
    ram_avail_gb: float
    vram_used_mb: Optional[int]
    vram_total_mb: Optional[int]
    total_videos: int
    sampled_videos: int
    video_width: int
    video_height: int
    video_fps: float
    avg_video_duration_sec: float
    yolo_bench_device: str
    yolo_bench_fps: Optional[float]
    yolo_bench_ms: Optional[float]
    yolo_bench_frames: int
    static_object_ratio: float  # サンプル内で静止物体が映っていたフレーム割合
    avg_box_area_ratio: Optional[float]
    avg_box_conf: Optional[float]
    avg_motion_score: float
    vlm_bench_sec_per_frame: Optional[float]
    vlm_bench_batch_sec: Optional[float]
    vlm_bench_frames: int
    vlm_bench_ok: bool
    vlm_bench_note: str
    source_desc: str
    elapsed_sec: float


@dataclass
class AutoTuneItem:
    """ユーザーへ提示する1設定項目の推奨提案。"""

    key: str  # AppConfig のフィールド名
    category: str
    label: str
    current_value: Any
    recommended_value: Any
    reason: str
    changed: bool
    selected: bool = True  # デフォルトは全項目適用（ユーザーがチェックを外せる）


@dataclass
class AutoTuneReport:
    """AI自動最適化の最終レポート（モーダル表示用）。"""

    benchmark: AutoTuneBenchmarkSummary
    items: List[AutoTuneItem] = field(default_factory=list)


def _pick_evenly_spaced_videos(video_files: Sequence[str], max_count: int = 4) -> List[str]:
    """動画一覧から時間帯が偏らないよう均等に最大 max_count 本を抽出する。"""
    n = len(video_files)
    if n <= max_count:
        return list(video_files)
    indices = sorted(
        {int(round(i * (n - 1) / float(max_count - 1))) for i in range(max_count)}
    )
    return [video_files[idx] for idx in indices]


def _extract_benchmark_frames(
    sample_videos: Sequence[str],
    frames_per_video: int = 4,
    root_dir: str = "",
) -> Tuple[List[Tuple[np.ndarray, str, str, float, str]], int, int, float, float]:
    """
    複数動画から均等間隔でフレームとメタデータを抽出する。

    Returns:
        (抽出フレームリスト, 代表width, 代表height, 代表fps, 平均動画長秒)
    """
    extracted: List[Tuple[np.ndarray, str, str, float, str]] = []
    widths: List[int] = []
    heights: List[int] = []
    fps_list: List[float] = []
    durations: List[float] = []

    for vp in sample_videos:
        meta = probe_video_metadata(vp)
        if not meta:
            continue
        widths.append(meta.width)
        heights.append(meta.height)
        fps_list.append(meta.fps)
        durations.append(meta.duration_sec)

        start_dt, _ = parse_video_start_datetime(vp, duration_sec=meta.duration_sec)
        rel_name = format_relative_video_label(vp, root_dir) if root_dir else os.path.basename(vp)

        cap = cv2.VideoCapture(vp)
        if not cap.isOpened():
            continue
        try:
            total_f = max(1, meta.total_frames)
            # 動画内で2秒前後間隔または均等に frames_per_video 枚取得
            step = max(1, min(int(meta.fps * 2.0), total_f // max(1, frames_per_video)))
            idx = 0
            got = 0
            while got < frames_per_video and idx < total_f:
                if idx > 0:
                    for _ in range(step - 1):
                        if not cap.grab():
                            break
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                sec = idx / meta.fps
                actual_str = (start_dt + timedelta(seconds=sec)).strftime("%Y-%m-%d %H:%M:%S")
                extracted.append((frame, vp, rel_name, sec, actual_str))
                got += 1
                idx += step
        finally:
            cap.release()

    rep_w = int(round(sum(widths) / len(widths))) if widths else 1920
    rep_h = int(round(sum(heights) / len(heights))) if heights else 1080
    rep_fps = round(sum(fps_list) / len(fps_list), 2) if fps_list else 30.0
    avg_dur = round(sum(durations) / len(durations), 1) if durations else 60.0
    return extracted, rep_w, rep_h, rep_fps, avg_dur


def _compute_rule_based_recommendations(
    current_cfg: AppConfig,
    bench: AutoTuneBenchmarkSummary,
    hw_devices: Sequence[HardwareDevice],
    default_hw: HardwareDevice,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """ベンチマーク実測値とPCスペックから全詳細設定項目の堅実な推奨値と理由を算出する。"""
    rec: Dict[str, Any] = {}
    reasons: Dict[str, str] = {}

    is_4k = (bench.video_width * bench.video_height) > (1920 * 1080)
    total_hours = (bench.total_videos * bench.avg_video_duration_sec) / 3600.0
    by_key = {d.key: d for d in hw_devices if d.available}

    # 1. 推論デバイス（複数専用アクセラレータの並列実行も自動推奨）
    vram_total = bench.vram_total_mb or 0
    vram_used = bench.vram_used_mb or 0
    vram_free = max(0, vram_total - vram_used) if vram_total > 0 else 0

    parallel_keys: List[str] = []
    if "ov_npu" in by_key:
        parallel_keys.append("ov_npu")
    if "ov_gpu" in by_key:
        parallel_keys.append("ov_gpu")
    # CUDA は大容量 VRAM または現在の空き VRAM が 2,000MB 以上あれば並列参加を推奨
    if "cuda" in by_key and (vram_total >= 12000 or vram_free >= 2000 or not parallel_keys):
        parallel_keys.append("cuda")
    if not parallel_keys:
        parallel_keys = [default_hw.key]

    rec["selected_device_keys"] = parallel_keys
    if len(parallel_keys) >= 2:
        tag_map = {"ov_npu": "NPU", "ov_gpu": "iGPU", "cuda": "CUDA", "ov_cpu": "OV-CPU", "torch_cpu": "CPU"}
        joined = " + ".join(tag_map.get(k, k) for k in parallel_keys)
        vram_note = f"（VRAM空き {vram_free}MB の余裕あり）" if ("cuda" in parallel_keys and vram_free >= 2000) else ""
        reasons["selected_device_keys"] = (
            f"専用アクセラレータ {len(parallel_keys)} 基並列 ({joined}) により CPU 動画デコードと競合せず高速化{vram_note}"
        )
    else:
        reasons["selected_device_keys"] = f"検出された最適デバイス ({by_key[parallel_keys[0]].label}) を推奨"

    rec_dev = by_key[parallel_keys[0]]
    rec["device_label"] = rec_dev.label
    reasons["device_label"] = reasons["selected_device_keys"]

    # 2. YOLO モデル（YOLO26n/s/m/l/x フルラインナップ考慮）
    yolo_fps = bench.yolo_bench_fps or 25.0
    cur_model = (current_cfg.yolo_model or "自動").strip()
    cur_low = cur_model.lower()
    is_heavy_y26 = cur_low in ("yolo26m.pt", "yolo26l.pt", "yolo26x.pt")

    if cur_model == "自動" or Path(cur_model).is_file():
        if yolo_fps < 15.0 and total_hours >= 6.0 and cur_model == "自動":
            rec["yolo_model"] = "yolo26n.pt"
            reasons["yolo_model"] = (
                f"実測 {yolo_fps:.1f} fps・録画合計 {total_hours:.1f} 時間のため、より軽量高速な yolo26n.pt を推奨"
            )
        else:
            rec["yolo_model"] = cur_model
            reasons["yolo_model"] = (
                f"実測 {yolo_fps:.1f} fps と十分な速度のため現在のモデル ({rec['yolo_model']}) が最適"
            )
    elif is_heavy_y26:
        if yolo_fps < 15.0 and total_hours >= 6.0:
            rec["yolo_model"] = "yolo26s.pt"
            reasons["yolo_model"] = (
                f"現在の {cur_model} は実測 {yolo_fps:.1f} fps と重めのため、バランス型の yolo26s.pt へ軽量化を推奨"
            )
        else:
            rec["yolo_model"] = cur_model
            reasons["yolo_model"] = (
                f"実測 {yolo_fps:.1f} fps と十分な推論余力があるため高精度な {cur_model} の維持を推奨"
            )
    elif cur_low in ("yolo26n.pt", "yolo26s.pt"):
        if yolo_fps < 15.0 and total_hours >= 6.0 and cur_low != "yolo26n.pt":
            rec["yolo_model"] = "yolo26n.pt"
            reasons["yolo_model"] = f"実測 {yolo_fps:.1f} fps のため軽量な yolo26n.pt で処理時間を短縮"
        else:
            rec["yolo_model"] = cur_model
            reasons["yolo_model"] = f"実測 {yolo_fps:.1f} fps・YOLO26 の速度と精度バランスが良好な {cur_model} を維持"
    else:
        if yolo_fps < 15.0 and total_hours >= 6.0:
            rec["yolo_model"] = "yolo26n.pt"
            reasons["yolo_model"] = f"実測 {yolo_fps:.1f} fps のため最新・軽量な yolo26n.pt を推奨"
        else:
            rec["yolo_model"] = "yolo26s.pt"
            reasons["yolo_model"] = f"実測 {yolo_fps:.1f} fps・最新世代で精度と速度の両立に優れる yolo26s.pt を推奨"

    # 3. OpenVINO 量子化精度
    rec["openvino_precision"] = OPENVINO_PRECISION_OPTIONS[0]  # FP16
    reasons["openvino_precision"] = (
        "キャリブレーション不要で高速・高精度かつキャッシュ再利用が安定する FP16 を推奨"
    )

    # 4. YOLO 入力サイズ (imgsz)
    if bench.avg_box_area_ratio is not None and bench.avg_box_area_ratio < 0.012 and yolo_fps >= 40.0:
        rec["yolo_imgsz"] = 960
        reasons["yolo_imgsz"] = (
            f"検出対象が小さめ (平均面積比 {bench.avg_box_area_ratio * 100:.2f}%) で推論余力 ({yolo_fps:.0f}fps) があるため 960 を推奨"
        )
    else:
        rec["yolo_imgsz"] = 640
        reasons["yolo_imgsz"] = "速度と検出精度のバランスが最も良い標準サイズ 640 を推奨"

    # 5. 初期信頼度閾値 (base_yolo_conf)
    if bench.avg_box_conf is not None:
        if bench.static_object_ratio >= 0.5 and bench.avg_box_conf >= 0.65:
            rec_conf = 0.50
            conf_reason = (
                f"実測平均信頼度 {bench.avg_box_conf:.2f} と安定しており、標準の 0.50 で誤検知と見逃しを両立"
            )
        elif bench.avg_box_conf < 0.52:
            rec_conf = 0.40
            conf_reason = (
                f"暗所・遠景等で実測平均信頼度が低め ({bench.avg_box_conf:.2f}) のため 0.40 に緩和を推奨"
            )
        else:
            rec_conf = 0.50
            conf_reason = f"実測平均信頼度 {bench.avg_box_conf:.2f} に基づき標準値 0.50 を推奨"
    else:
        rec_conf = 0.45
        conf_reason = "サンプル内で対象物体が少なかったため、見逃し防止のためやや広めの 0.45 を推奨"
    rec["base_yolo_conf"] = rec_conf
    reasons["base_yolo_conf"] = conf_reason

    # 6. 最小検出物体面積比 (min_area_ratio)
    if bench.avg_box_area_ratio is not None:
        if bench.avg_box_area_ratio < 0.015:
            rec_area = 0.003
            area_reason = (
                f"対象物体が小さめ (平均 {bench.avg_box_area_ratio * 100:.2f}%) のため遠方の人も拾える 0.003 を推奨"
            )
        else:
            rec_area = 0.005
            area_reason = (
                f"実測平均面積比 {bench.avg_box_area_ratio * 100:.2f}% に基づきノイズ除去と検出を両立する 0.005 を推奨"
            )
    else:
        rec_area = 0.005
        area_reason = "定点防犯カメラの標準的な最小面積比 0.005 (画面の 0.5%) を推奨"
    rec["min_area_ratio"] = rec_area
    reasons["min_area_ratio"] = area_reason

    # 7. 静止物体フィルタ & 人物保護 & 最小移動量
    has_static_scene = bench.static_object_ratio >= 0.35
    rec["ignore_static_objects"] = True
    reasons["ignore_static_objects"] = (
        f"サンプルの {bench.static_object_ratio * 100:.0f}% で常時映り込む物体を検出。駐車車両等の無駄な AI 送信を防ぐため ON を推奨"
        if has_static_scene
        else "定点カメラでは駐車車両等の重複送信防止のため静止物体除外 ON を推奨"
    )

    rec["protect_static_person"] = True
    reasons["protect_static_person"] = (
        "不審者がカメラ前で立ち止まる（滞留）ケースを見逃さないため人物保護 ON を推奨"
    )

    rec_move = round(max(12.0, min(30.0, bench.video_width * 0.008)), 1)
    rec["min_move_dist_px"] = rec_move
    reasons["min_move_dist_px"] = (
        f"解像度 {bench.video_width}x{bench.video_height} に対し幅の約 0.8% ({rec_move:.1f}px) を移動判定閾値として推奨"
    )

    # 8. アダプティブ閾値制御
    if total_hours >= 12.0 and has_static_scene:
        rec["use_adaptive_threshold"] = False
        reasons["use_adaptive_threshold"] = (
            "ROI 静止物体フィルタが有効なため、閾値固定 (OFF) の方が深夜帯の低信頼度人物を取りこぼしにくく安定"
        )
    else:
        rec["use_adaptive_threshold"] = False
        reasons["use_adaptive_threshold"] = (
            "一定の検知感度を保ちやすい OFF を基本推奨（誤検知が多い環境のみ ON）"
        )

    # 9. サンプリング間隔（実測 YOLO FPS と総動画時間から算出）
    if yolo_fps >= 55.0:
        rec_norm = 0.5 if not is_4k else 0.75
        rec_high = 0.2
        norm_reason = f"実測 YOLO {yolo_fps:.1f} fps と高速なため、見逃しの少ない {rec_norm} 秒間隔を推奨"
    elif yolo_fps >= 25.0:
        rec_norm = 0.75 if total_hours >= 12.0 else 0.5
        rec_high = 0.25
        norm_reason = f"実測 YOLO {yolo_fps:.1f} fps・録画 {total_hours:.1f} 時間に対し速度と精度のバランスが良い {rec_norm} 秒を推奨"
    else:
        rec_norm = 1.0 if total_hours >= 6.0 else 0.75
        rec_high = 0.3
        norm_reason = f"実測 YOLO {yolo_fps:.1f} fps に合わせ、現実的な完走時間に収める {rec_norm} 秒間隔を推奨"
    rec["normal_interval_sec"] = rec_norm
    reasons["normal_interval_sec"] = norm_reason

    rec["high_interval_sec"] = rec_high
    reasons["high_interval_sec"] = (
        f"物体検知後に前後の詳細な動きを捉える高頻度間隔として {rec_high} 秒を推奨"
    )

    rec["tracking_duration_sec"] = 5.0
    reasons["tracking_duration_sec"] = "検知後 5 秒間を高頻度追跡し、行動の前後文脈を確保"

    # 10. VLM 送信間隔・バッチサイズ・AI待機キュー・画像リサイズ・タイムアウト・思考抑制
    vlm_spf = bench.vlm_bench_sec_per_frame
    if vlm_spf is not None and vlm_spf > 0:
        if vlm_spf <= 1.25 and (vram_free >= 1800 or vram_total == 0):
            rec_batch = 10
            rec_collect = 1.0
            rec_img = 800
            batch_reason = (
                f"VLM 実測 {vlm_spf:.2f} 秒/枚・VRAM 余裕ありのため、時系列文脈を広く捉える 10 枚バッチを推奨"
            )
        elif vlm_spf <= 2.2:
            rec_batch = 8
            rec_collect = 1.2
            rec_img = 768
            batch_reason = f"VLM 実測 {vlm_spf:.2f} 秒/枚のため、応答待ちと文脈量のバランスが良い 8 枚バッチを推奨"
        else:
            rec_batch = 6
            rec_collect = 1.5
            rec_img = 640
            batch_reason = f"VLM 実測 {vlm_spf:.2f} 秒/枚とやや重めのため、軽量な 6 枚バッチ＋640px リサイズを推奨"
        rec_timeout = int(max(90, min(300, round(vlm_spf * rec_batch * 5.0 + 45))))
        timeout_reason = (
            f"実測 {vlm_spf:.2f} 秒/枚 × {rec_batch} 枚に十分な安全係数を見込み {rec_timeout} 秒を推奨"
        )
    else:
        rec_batch = 10 if (vram_free >= 1800 or bench.ram_total_gb >= 16.0) else 6
        rec_collect = 1.0
        rec_img = 800
        rec_timeout = 180
        batch_reason = f"時系列文脈を十分に捉えられる {rec_batch} 枚バッチを推奨"
        timeout_reason = "ローカル VLM 推論の標準安全値として 180 秒を推奨"

    low_ram_pc = bench.ram_total_gb <= 8.5 or bench.ram_avail_gb < 2.2
    if low_ram_pc:
        rec_batch = min(rec_batch, 8)
        rec_q_max = 30
        reasons["vlm_queue_max_size"] = (
            f"RAM 容量/空き ({bench.ram_avail_gb:.1f}/{bench.ram_total_gb:.1f}GB) に配慮し省メモリなキュー上限 {rec_q_max} 件を推奨"
        )
    else:
        rec_q_max = 50 if len(parallel_keys) <= 2 else 60
        reasons["vlm_queue_max_size"] = (
            f"YOLO 並列スキャンを AI 待ちで止めないよう省メモリ JPEG 圧縮キュー上限 {rec_q_max} 件を推奨"
        )
    rec["vlm_queue_max_size"] = rec_q_max

    rec["min_collect_interval_sec"] = rec_collect
    reasons["min_collect_interval_sec"] = (
        f"同一イベントで重複フレームを送りすぎないよう {rec_collect} 秒間隔で代表フレームを抽出"
    )
    rec["event_gap_flush_sec"] = 30.0
    reasons["event_gap_flush_sec"] = (
        "30 秒以上離れた検知は別イベントとして切り分け、異なる時間帯の混在を防止"
    )
    rec["vlm_batch_size"] = rec_batch
    reasons["vlm_batch_size"] = batch_reason
    rec["max_img_size"] = rec_img
    reasons["max_img_size"] = (
        f"VLM の画像トークン消費を抑えつつ人物・車両の特徴を判別できる {rec_img}px を推奨"
    )
    rec["disable_thinking"] = True
    reasons["disable_thinking"] = (
        "定型3行出力では思考プロセス抑制 (reasoning_effort=none) により数倍高速化・安定化できるため ON を推奨"
    )
    rec["max_tokens"] = 1024
    reasons["max_tokens"] = (
        "思考抑制 ON での簡潔出力には 1024 トークンで十分な余裕があり、異常長文の暴走も防止"
    )
    rec["vlm_timeout_sec"] = rec_timeout
    reasons["vlm_timeout_sec"] = timeout_reason

    return rec, reasons


def _refine_with_lm_studio(
    rule_rec: Dict[str, Any],
    rule_reasons: Dict[str, str],
    bench: AutoTuneBenchmarkSummary,
    raw_url: str,
    model_id: str,
    disable_thinking: bool,
    timeout: float = 25.0,
) -> Tuple[Dict[str, Any], Dict[str, str], bool]:
    """ベンチマーク実測サマリーを LM Studio へ渡し、安全範囲内で AI 調整とコメントを得る。"""
    tunable_keys = [
        "base_yolo_conf",
        "min_area_ratio",
        "min_move_dist_px",
        "normal_interval_sec",
        "high_interval_sec",
        "tracking_duration_sec",
        "min_collect_interval_sec",
        "event_gap_flush_sec",
        "vlm_batch_size",
        "max_img_size",
        "max_tokens",
        "ignore_static_objects",
        "protect_static_person",
        "use_adaptive_threshold",
        "disable_thinking",
    ]
    baseline_subset = {k: rule_rec[k] for k in tunable_keys if k in rule_rec}

    prompt = (
        "あなたは防犯カメラAI異常検知システムのチューニング専門家です。\n"
        "以下の実機ベンチマーク計測結果とベースライン推奨値を確認し、最適な設定値を JSON のみで出力してください。\n\n"
        "【実機ベンチマーク結果】\n"
        f"- PC: CPU {bench.cpu_cores}コア, RAM {bench.ram_total_gb:.1f}GB (空き {bench.ram_avail_gb:.1f}GB), "
        f"VRAM {bench.vram_used_mb or 0}/{bench.vram_total_mb or 0}MB\n"
        f"- 録画データ: 計 {bench.total_videos}本, {bench.video_width}x{bench.video_height} @ {bench.video_fps:.1f}fps, "
        f"平均長 {bench.avg_video_duration_sec:.0f}秒\n"
        f"- YOLO実測 ({bench.yolo_bench_device}): "
        f"{f'{bench.yolo_bench_fps:.1f} fps ({bench.yolo_bench_ms:.1f}ms/枚)' if bench.yolo_bench_fps else '未計測'}\n"
        f"- 映像傾向: 静止物体出現率 {bench.static_object_ratio * 100:.0f}%, "
        f"平均面積比 {f'{bench.avg_box_area_ratio * 100:.2f}%' if bench.avg_box_area_ratio else '不明'}, "
        f"平均信頼度 {f'{bench.avg_box_conf:.2f}' if bench.avg_box_conf else '不明'}\n"
        f"- VLM実測 ({model_id}): "
        f"{f'{bench.vlm_bench_sec_per_frame:.2f}秒/枚' if bench.vlm_bench_sec_per_frame else '未計測'}\n\n"
        f"【ベースライン推奨値】\n{json.dumps(baseline_subset, ensure_ascii=False)}\n\n"
        "以下のキーを持つ純粋な JSON オブジェクトのみ返答してください（説明文・コードブロック不要）:\n"
        '{"values": {上記と同じキーと最適値}, "notes": {調整したキーのみの短い日本語理由}}'
    )

    chat_url, _ = normalize_lm_endpoints(raw_url)
    try:
        res = _post_chat_with_thinking_fallback(
            chat_url,
            {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 900,
            },
            disable_thinking=disable_thinking,
            timeout=timeout,
        )
        if res.status_code != 200:
            return rule_rec, rule_reasons, False

        msg = res.json()["choices"][0]["message"]
        ans = (msg.get("content") or msg.get("reasoning_content") or "").strip()
        clean = _RE_THINK_TAG.sub("", _RE_GEMMA_THOUGHT.sub("", ans)).strip()
        # 最外の JSON オブジェクトを抽出
        start = clean.find("{")
        end = clean.rfind("}")
        if start < 0 or end <= start:
            return rule_rec, rule_reasons, False
        parsed = json.loads(clean[start : end + 1])
        ai_vals = parsed.get("values") if isinstance(parsed.get("values"), dict) else parsed
        ai_notes = parsed.get("notes") if isinstance(parsed.get("notes"), dict) else {}

        merged = dict(rule_rec)
        merged_reasons = dict(rule_reasons)

        # 安全な範囲へ厳格クランプしながら AI 提案を取り込む
        # min_area_ratio は遠方の人物見逃しを防ぐため上限 0.012 (画面の1.2%) に制限
        clamp_specs = {
            "base_yolo_conf": (float, 0.30, 0.70),
            "min_area_ratio": (float, 0.001, 0.012),
            "min_move_dist_px": (float, 8.0, 45.0),
            "normal_interval_sec": (float, 0.25, 2.5),
            "high_interval_sec": (float, 0.1, 0.8),
            "tracking_duration_sec": (float, 3.0, 15.0),
            "min_collect_interval_sec": (float, 0.5, 4.0),
            "event_gap_flush_sec": (float, 15.0, 120.0),
            "vlm_batch_size": (int, 4, 14),
            "vlm_queue_max_size": (int, 20, 120),
            "max_img_size": (int, 512, 1024),
            "max_tokens": (int, 512, 4096),
        }
        bool_keys = {
            "ignore_static_objects",
            "protect_static_person",
            "use_adaptive_threshold",
            "disable_thinking",
        }

        ai_overridden_keys = set()
        for k, (typ, lo, hi) in clamp_specs.items():
            if k in ai_vals and ai_vals[k] is not None:
                try:
                    val = typ(ai_vals[k])
                    val = max(lo, min(hi, val))
                    if typ is float:
                        val = round(val, 4 if k == "min_area_ratio" else 2)
                    if _values_differ(merged[k], val):
                        ai_overridden_keys.add(k)
                    merged[k] = val
                except (TypeError, ValueError):
                    pass

        for bk in bool_keys:
            if bk in ai_vals and isinstance(ai_vals[bk], bool):
                if _values_differ(merged[bk], ai_vals[bk]):
                    ai_overridden_keys.add(bk)
                merged[bk] = ai_vals[bk]

        # 高頻度間隔が通常間隔を上回る矛盾を防止
        if merged["high_interval_sec"] > merged["normal_interval_sec"]:
            merged["high_interval_sec"] = round(merged["normal_interval_sec"] * 0.4, 2)
            ai_overridden_keys.add("high_interval_sec")

        # 最終確定したバッチ枚数に合わせて API タイムアウトと理由を厳密同期
        if bench.vlm_bench_sec_per_frame and bench.vlm_bench_sec_per_frame > 0:
            final_batch = int(merged["vlm_batch_size"])
            synced_timeout = int(
                max(60, min(300, round(bench.vlm_bench_sec_per_frame * final_batch * 6.0 + 45)))
            )
            merged["vlm_timeout_sec"] = synced_timeout
            merged_reasons["vlm_timeout_sec"] = (
                f"実測 {bench.vlm_bench_sec_per_frame:.2f} 秒/枚 × {final_batch} 枚に十分な安全係数を見込み {synced_timeout} 秒を推奨"
            )

        # AI 調整理由の反映（AI が値を変更したのに理由を省略した場合は値と矛盾しない説明を生成）
        for k in ai_overridden_keys:
            note = ai_notes.get(k)
            if isinstance(note, str) and note.strip():
                merged_reasons[k] = f"[AI調整] {note.strip()[:90]}"
            else:
                val_str = (
                    ("ON" if merged[k] else "OFF")
                    if isinstance(merged[k], bool)
                    else str(merged[k])
                )
                merged_reasons[k] = (
                    f"[AI調整] 実測ベンチマーク結果を踏まえ {val_str} へ最適化"
                )
        for k, note in ai_notes.items():
            if (
                k in merged_reasons
                and k not in ai_overridden_keys
                and isinstance(note, str)
                and note.strip()
            ):
                merged_reasons[k] = f"[AI確認] {note.strip()[:90]}"

        return merged, merged_reasons, True
    except Exception:
        return rule_rec, rule_reasons, False


_ITEM_METADATA: List[Tuple[str, str, str]] = [
    ("selected_device_keys", "ハードウェア & YOLO", "並列推論デバイス"),
    ("yolo_model", "ハードウェア & YOLO", "YOLOモデル"),
    ("openvino_precision", "ハードウェア & YOLO", "OpenVINO量子化"),
    ("yolo_imgsz", "ハードウェア & YOLO", "推論入力サイズ (imgsz)"),
    ("base_yolo_conf", "YOLO 検出・誤検知対策", "初期信頼度閾値 (Base Conf)"),
    ("min_area_ratio", "YOLO 検出・誤検知対策", "最小検出面積比"),
    ("ignore_static_objects", "YOLO 検出・誤検知対策", "静止物体フィルタ"),
    ("protect_static_person", "YOLO 検出・誤検知対策", "人物の滞留保護"),
    ("min_move_dist_px", "YOLO 検出・誤検知対策", "最小移動量閾値 (px)"),
    ("use_adaptive_threshold", "YOLO 検出・誤検知対策", "アダプティブ閾値制御"),
    ("normal_interval_sec", "サンプリング & 追跡", "通常時サンプリング (秒)"),
    ("high_interval_sec", "サンプリング & 追跡", "検知時サンプリング (秒)"),
    ("tracking_duration_sec", "サンプリング & 追跡", "検知時追跡時間 (秒)"),
    ("min_collect_interval_sec", "サンプリング & 追跡", "VLM最小収集間隔 (秒)"),
    ("event_gap_flush_sec", "サンプリング & 追跡", "別イベント区切り時間差 (秒)"),
    ("vlm_batch_size", "LM Studio (VLM)", "1回最大バッチ枚数"),
    ("vlm_queue_max_size", "LM Studio (VLM)", "AI処理待ちキュー上限 (件)"),
    ("max_img_size", "LM Studio (VLM)", "画像リサイズ最大長 (px)"),
    ("disable_thinking", "LM Studio (VLM)", "高速モード (思考抑制)"),
    ("max_tokens", "LM Studio (VLM)", "Max Tokens"),
    ("vlm_timeout_sec", "LM Studio (VLM)", "APIタイムアウト (秒)"),
]


def _values_differ(a: Any, b: Any) -> bool:
    if isinstance(a, list) or isinstance(b, list):
        return [str(x) for x in (a or [])] != [str(x) for x in (b or [])]
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) != bool(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) > 1e-6
    return str(a).strip() != str(b).strip()


def run_benchmark_and_auto_tune(
    current_cfg: AppConfig,
    hw_devices: Sequence[HardwareDevice],
    default_hw: HardwareDevice,
    on_log: Callable[[str], None],
    on_status: Optional[Callable[[str, float], None]] = None,
) -> AutoTuneReport:
    """
    複数動画サンプリング → YOLO実測ベンチマーク → LM Studio VLM実測ベンチマーク →
    詳細設定20項目の最適化レポートを生成する。
    """
    t_start = time.perf_counter()
    emit = on_status or (lambda _txt, _ratio: None)

    emit("[1/4] PCスペックと動画フォルダを調査中...", 0.10)
    cpu_cores = psutil.cpu_count(logical=True) or 4
    vm = psutil.virtual_memory()
    ram_total_gb = round(vm.total / (1024**3), 1)
    ram_avail_gb = round(vm.available / (1024**3), 1)
    vram_info = get_nvidia_vram_usage()
    vram_used_mb = vram_info[0] if vram_info else None
    vram_total_mb = vram_info[1] if vram_info else None

    all_videos = get_sorted_videos(current_cfg.video_dir)
    sample_videos = _pick_evenly_spaced_videos(all_videos, max_count=4)
    if sample_videos:
        on_log(
            f"📹 [自動設定] 計 {len(all_videos)} 本から均等に {len(sample_videos)} 本をサンプリングして実測します。"
        )
        extracted, rep_w, rep_h, rep_fps, avg_dur = _extract_benchmark_frames(
            sample_videos, frames_per_video=4, root_dir=current_cfg.video_dir
        )
    else:
        on_log("ℹ️ [自動設定] 動画が見つからないため、合成1080pフレームでハードウェアのみベンチマークします。")
        extracted = []
        rep_w, rep_h, rep_fps, avg_dur = 1920, 1080, 30.0, 60.0

    # 2. YOLO 実測ベンチマーク（先頭の選択デバイスで計測）
    emit("[2/4] YOLO 実測ベンチマークを実行中...", 0.35)
    hw_by_label = {d.label: d for d in hw_devices if d.available}
    hw_by_key = {d.key: d for d in hw_devices if d.available}
    if current_cfg.selected_device_keys and current_cfg.selected_device_keys[0] in hw_by_key:
        bench_hw = hw_by_key[current_cfg.selected_device_keys[0]]
    else:
        bench_hw = hw_by_label.get(current_cfg.device_label, default_hw)

    yolo_fps: Optional[float] = None
    yolo_ms: Optional[float] = None
    yolo_frames_count = 0
    static_ratio = 0.0
    avg_area: Optional[float] = None
    avg_conf: Optional[float] = None
    avg_motion = 0.0
    bench_device_actual = bench_hw.label

    bench_frames = (
        [item[0] for item in extracted]
        if extracted
        else [np.zeros((1080, 1920, 3), dtype=np.uint8) for _ in range(8)]
    )

    detector: Optional[YoloDetector] = None
    try:
        detector = YoloDetector.load(
            model_input=current_cfg.yolo_model,
            hw_device=bench_hw,
            openvino_precision=current_cfg.openvino_precision,
            imgsz=current_cfg.yolo_imgsz,
            cache_root=get_writable_data_dir(),
            log_fn=on_log,
        )
        bench_device_actual = detector.device_label

        # 実測推論ループ＋映像傾向の統計収集
        prev_gray = None
        motion_vals: List[float] = []
        areas: List[float] = []
        confs: List[float] = []
        frames_with_target = 0
        target_set = (
            {c.strip().lower() for c in current_cfg.target_classes if c.strip()}
            if current_cfg.target_classes
            else None
        )
        prec_kw = detector.get_predict_precision_kwargs()

        t_yolo0 = time.perf_counter()
        for f in bench_frames:
            m_score, prev_gray, _ = calc_frame_motion(prev_gray, f)
            motion_vals.append(m_score)
            res = detector.model(
                f,
                device=detector.device_arg,
                conf=0.30,
                imgsz=current_cfg.yolo_imgsz,
                max_det=100,
                verbose=False,
                **prec_kw,
            )[0]
            fh, fw = f.shape[:2]
            f_area = float(max(1, fh * fw))
            hit = False
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy_np = res.boxes.xyxy.cpu().numpy()
                conf_np = res.boxes.conf.cpu().numpy()
                cls_np = res.boxes.cls.cpu().numpy()
                for i in range(len(cls_np)):
                    cid = int(cls_np[i])
                    cname = str(detector.names.get(cid, cid)).lower()
                    if target_set is not None and cname not in target_set:
                        continue
                    x1, y1, x2, y2 = float(xyxy_np[i, 0]), float(xyxy_np[i, 1]), float(xyxy_np[i, 2]), float(xyxy_np[i, 3])
                    ar = max(0.0, (x2 - x1) * (y2 - y1)) / f_area
                    areas.append(ar)
                    confs.append(float(conf_np[i]))
                    hit = True
            if hit:
                frames_with_target += 1
        t_yolo_el = time.perf_counter() - t_yolo0

        yolo_frames_count = len(bench_frames)
        if t_yolo_el > 0 and yolo_frames_count > 0:
            yolo_fps = yolo_frames_count / t_yolo_el
            yolo_ms = (t_yolo_el / yolo_frames_count) * 1000.0
            on_log(
                f"⚡ [ベンチマーク] YOLO ({bench_device_actual}): "
                f"{yolo_fps:.1f} fps ({yolo_ms:.1f} ms/枚, {yolo_frames_count}枚実測)"
            )
        if extracted:
            static_ratio = frames_with_target / float(max(1, yolo_frames_count))
            avg_area = (sum(areas) / len(areas)) if areas else None
            avg_conf = (sum(confs) / len(confs)) if confs else None
            avg_motion = (sum(motion_vals) / len(motion_vals)) if motion_vals else 0.0
    except Exception as exc:
        on_log(f"⚠️ [自動設定] YOLO ベンチマークをスキップしました: {exc}")
    finally:
        if detector is not None:
            detector.release()
            detector = None

    # 3. LM Studio (VLM) 実測ベンチマーク（サンプル 3 枚を省メモリ圧縮して実送信し、生配列は即解放）
    emit("[3/4] LM Studio (VLM) 応答速度を実測中...", 0.68)
    vlm_spf: Optional[float] = None
    vlm_batch_sec: Optional[float] = None
    vlm_bench_frames = 0
    vlm_ok = False
    vlm_note = "未計測"

    vlm_sample_payloads: List[VlmFramePayload] = []
    if extracted:
        step_v = max(1, len(extracted) // 3)
        for frame, vp, rel_name, sec, actual_str in extracted[::step_v][:3]:
            vlm_sample_payloads.append(
                VlmFramePayload.from_bgr_frame(
                    frame=frame,
                    video_path=vp,
                    rel_video_name=rel_name,
                    sec=sec,
                    actual_time_str=actual_str,
                    has_person=False,
                    impact_score=0.1,
                    trigger_reason="ベンチマーク用サンプル",
                    max_img_size=current_cfg.max_img_size,
                )
            )
    else:
        for i in range(2):
            vlm_sample_payloads.append(
                VlmFramePayload.from_bgr_frame(
                    frame=bench_frames[i],
                    video_path="benchmark.mp4",
                    rel_video_name="benchmark.mp4",
                    sec=float(i),
                    actual_time_str="2026-01-01 00:00:00",
                    has_person=False,
                    impact_score=0.1,
                    trigger_reason="ベンチマーク用ダミー",
                    max_img_size=current_cfg.max_img_size,
                )
            )
    # 1080p 生フレーム約100MB を VLM 呼び出し前に即解放
    extracted.clear()
    bench_frames.clear()

    try:
        vlm_bench_frames = len(vlm_sample_payloads)
        parsed, err_msg, elapsed_vlm = analyze_frames_batch(
            batch_items=vlm_sample_payloads,
            raw_url=current_cfg.lm_url,
            model_id=current_cfg.lm_model,
            prompt_text=current_cfg.prompt_text,
            max_tokens=min(512, current_cfg.max_tokens),
            max_img_size=current_cfg.max_img_size,
            timeout=60.0,
            disable_thinking=True,
        )
        if err_msg is None and parsed is not None and elapsed_vlm > 0:
            vlm_ok = True
            vlm_batch_sec = elapsed_vlm
            vlm_spf = elapsed_vlm / float(vlm_bench_frames)
            vlm_note = f"{vlm_spf:.2f} 秒/枚 ({vlm_bench_frames}枚合計 {elapsed_vlm:.2f}秒)"
            on_log(f"🤖 [ベンチマーク] LM Studio ({current_cfg.lm_model}): {vlm_note}")
        else:
            vlm_note = f"計測失敗: {err_msg}"
            on_log(f"⚠️ [自動設定] VLM ベンチマーク失敗 ({err_msg}) — ルールベースで算出します。")
    except Exception as exc:
        vlm_note = f"通信エラー: {exc}"
        on_log(f"⚠️ [自動設定] VLM ベンチマーク例外: {exc}")

    # 4. 最適パラメータ算出（ルールベース＋LM Studio 協調）
    emit("[4/4] 実測データに基づき最適設定を算出中...", 0.88)
    bench = AutoTuneBenchmarkSummary(
        cpu_cores=cpu_cores,
        ram_total_gb=ram_total_gb,
        ram_avail_gb=ram_avail_gb,
        vram_used_mb=vram_used_mb,
        vram_total_mb=vram_total_mb,
        total_videos=len(all_videos),
        sampled_videos=len(sample_videos),
        video_width=rep_w,
        video_height=rep_h,
        video_fps=rep_fps,
        avg_video_duration_sec=avg_dur,
        yolo_bench_device=bench_device_actual,
        yolo_bench_fps=yolo_fps,
        yolo_bench_ms=yolo_ms,
        yolo_bench_frames=yolo_frames_count,
        static_object_ratio=static_ratio,
        avg_box_area_ratio=avg_area,
        avg_box_conf=avg_conf,
        avg_motion_score=avg_motion,
        vlm_bench_sec_per_frame=vlm_spf,
        vlm_bench_batch_sec=vlm_batch_sec,
        vlm_bench_frames=vlm_bench_frames,
        vlm_bench_ok=vlm_ok,
        vlm_bench_note=vlm_note,
        source_desc="ベンチマーク実測＋ルールベース最適化",
        elapsed_sec=0.0,
    )

    rule_rec, rule_reasons = _compute_rule_based_recommendations(
        current_cfg, bench, hw_devices, default_hw
    )

    ai_used = False
    if vlm_ok:
        final_rec, final_reasons, ai_used = _refine_with_lm_studio(
            rule_rec=rule_rec,
            rule_reasons=rule_reasons,
            bench=bench,
            raw_url=current_cfg.lm_url,
            model_id=current_cfg.lm_model,
            disable_thinking=True,
        )
    else:
        final_rec, final_reasons = rule_rec, rule_reasons

    bench.source_desc = (
        f"実測ベンチマーク ＋ AI ({current_cfg.lm_model}) 協調最適化"
        if ai_used
        else "実測ベンチマーク ＋ データ駆動最適化"
    )
    bench.elapsed_sec = time.perf_counter() - t_start

    # 各項目を AutoTuneItem へ構築（既定は全て selected=True）
    items: List[AutoTuneItem] = []
    for key, category, label in _ITEM_METADATA:
        if key not in final_rec:
            continue
        curr_val = getattr(current_cfg, key)
        if key == "selected_device_keys" and not curr_val:
            # 未保存時は現在選択中ラベルまたは既定デバイスを現在値として比較
            curr_val = [bench_hw.key]
        rec_val = final_rec[key]
        items.append(
            AutoTuneItem(
                key=key,
                category=category,
                label=label,
                current_value=curr_val,
                recommended_value=rec_val,
                reason=final_reasons.get(key, ""),
                changed=_values_differ(curr_val, rec_val),
                selected=True,
            )
        )

    emit("自動最適設定の算出が完了しました。", 1.0)
    return AutoTuneReport(benchmark=bench, items=items)
