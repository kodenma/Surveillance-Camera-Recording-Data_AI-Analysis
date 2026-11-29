"""アプリケーション設定データモデルおよび永続化管理。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
from typing import List, Tuple

from .constants import (
    DEFAULT_AI_PROMPT,
    DEFAULT_LM_MODEL,
    DEFAULT_LM_URL,
    DEFAULT_TARGET_CLASSES,
    OPENVINO_PRECISION_OPTIONS,
)


@dataclass
class AppConfig:
    """解析およびUI設定のスナップショット（スレッド間受け渡しにも使用）。"""

    # 入出力フォルダ
    video_dir: str = ""
    save_dir: str = ""

    # ハードウェア & YOLOモデル設定
    device_label: str = ""
    selected_device_keys: List[str] = field(default_factory=list)  # 空なら推奨デバイスを自動選択
    yolo_model: str = "自動"
    openvino_precision: str = OPENVINO_PRECISION_OPTIONS[0]
    yolo_imgsz: int = 640

    # 検出対象クラス（空リストの場合は全クラス対象）
    target_classes: List[str] = field(
        default_factory=lambda: list(DEFAULT_TARGET_CLASSES)
    )

    # YOLO 検出・アダプティブ制御設定
    base_yolo_conf: float = 0.50
    min_area_ratio: float = 0.005
    use_adaptive_threshold: bool = False

    # 静止物体フィルタ設定
    ignore_static_objects: bool = True
    protect_static_person: bool = True  # 人物の立ち止まり(滞留)は静止除外しない
    min_move_dist_px: float = 15.0

    # サンプリング & 追跡設定
    normal_interval_sec: float = 0.5
    high_interval_sec: float = 0.2
    tracking_duration_sec: float = 5.0
    min_collect_interval_sec: float = 1.0
    event_gap_flush_sec: float = 30.0

    # LM Studio (VLM) 連携設定
    lm_url: str = DEFAULT_LM_URL
    lm_model: str = DEFAULT_LM_MODEL
    vlm_batch_size: int = 10
    vlm_queue_max_size: int = 50
    max_img_size: int = 800
    max_tokens: int = 1024
    vlm_timeout_sec: int = 180
    disable_thinking: bool = True  # 思考モードを抑制して高速化 (reasoning_effort=none)
    prompt_text: str = DEFAULT_AI_PROMPT

    # 保存 & ログ設定
    save_person_on_normal: bool = False
    debug_mode: bool = False

    def sanitized(self) -> "AppConfig":
        """数値範囲を安全な範囲へ正規化したコピーを返す。"""
        cfg = AppConfig(**asdict(self))
        cfg.video_dir = cfg.video_dir.strip()
        cfg.save_dir = cfg.save_dir.strip()
        cfg.lm_url = cfg.lm_url.strip() or DEFAULT_LM_URL
        cfg.lm_model = cfg.lm_model.strip() or DEFAULT_LM_MODEL
        cfg.yolo_model = cfg.yolo_model.strip() or "自動"
        cfg.yolo_imgsz = max(320, min(1280, int(cfg.yolo_imgsz)))
        cfg.base_yolo_conf = max(0.05, min(0.95, float(cfg.base_yolo_conf)))
        cfg.min_area_ratio = max(0.0001, min(0.5, float(cfg.min_area_ratio)))
        cfg.min_move_dist_px = max(1.0, min(500.0, float(cfg.min_move_dist_px)))
        cfg.normal_interval_sec = max(0.0, min(60.0, float(cfg.normal_interval_sec)))
        cfg.high_interval_sec = max(0.0, min(10.0, float(cfg.high_interval_sec)))
        cfg.tracking_duration_sec = max(0.5, min(120.0, float(cfg.tracking_duration_sec)))
        cfg.min_collect_interval_sec = max(
            0.1, min(30.0, float(cfg.min_collect_interval_sec))
        )
        cfg.event_gap_flush_sec = max(5.0, min(600.0, float(cfg.event_gap_flush_sec)))
        cfg.vlm_batch_size = max(1, min(30, int(cfg.vlm_batch_size)))
        cfg.vlm_queue_max_size = max(4, min(200, int(cfg.vlm_queue_max_size)))
        cfg.max_img_size = max(256, min(1920, int(cfg.max_img_size)))
        cfg.max_tokens = max(128, min(16384, int(cfg.max_tokens)))
        cfg.vlm_timeout_sec = max(15, min(900, int(cfg.vlm_timeout_sec)))
        cfg.selected_device_keys = [
            k.strip() for k in cfg.selected_device_keys if isinstance(k, str) and k.strip()
        ]
        cfg.target_classes = [
            c.strip() for c in cfg.target_classes if isinstance(c, str) and c.strip()
        ]
        return cfg

    def validate_for_run(self) -> Tuple[bool, str]:
        """解析開始前の必須項目バリデーション。"""
        if not self.video_dir or self.video_dir == "未指定":
            return False, "動画フォルダを指定してください。"
        if not os.path.isdir(self.video_dir):
            return False, f"動画フォルダが存在しません:\n{self.video_dir}"

        if not self.save_dir or self.save_dir == "未指定":
            return False, "保存フォルダを指定してください。"
        try:
            os.makedirs(self.save_dir, exist_ok=True)
            # 書き込み権限チェック
            probe = Path(self.save_dir) / ".write_probe.tmp"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
        except Exception as exc:
            return False, f"保存フォルダへ書き込めません:\n{self.save_dir}\n({exc})"

        if not self.lm_url.startswith(("http://", "https://")):
            return False, "LM Studio URL は http:// または https:// で始まる形式で入力してください。"

        if not self.lm_model:
            return False, "VLMモデル名を指定してください。"

        return True, ""


def save_config(cfg: AppConfig, config_path: Path) -> bool:
    """設定を JSON ファイルへ保存する。"""
    try:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(asdict(cfg.sanitized()), f, ensure_ascii=False, indent=2)
        return True
    except Exception:
        return False


def load_config(config_path: Path) -> AppConfig:
    """JSON ファイルから設定を読み込む（存在しない・破損時はデフォルト返却）。"""
    if not config_path.exists():
        return AppConfig()
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            return AppConfig()
        valid_keys = set(AppConfig.__dataclass_fields__.keys())
        filtered = {k: v for k, v in raw.items() if k in valid_keys}
        return AppConfig(**filtered).sanitized()
    except Exception:
        return AppConfig()
