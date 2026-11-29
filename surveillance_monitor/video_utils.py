"""動画ファイル探索・撮影日時復元・高速フレーム読み込みユーティリティ。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import os
from pathlib import Path
import re
from typing import Callable, Generator, List, Optional, Tuple
import cv2
import numpy as np

from .constants import VIDEO_EXTENSIONS

# パターン1: .../20261124/12/34.mp4  または  .../20261124/12/3456.mp4
_RE_DIR_TIME = re.compile(
    r"(\d{8})[\\/](\d{2})[\\/](\d{2})(\d{2})?\.[a-z0-9]+$", re.IGNORECASE
)
# パターン2: ...20261124_123456... / ...2026-11-24_12-34-56... / ...20261124-1234...
_RE_FULL_TS = re.compile(
    r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})[T_\-\s]?(\d{2})[-_:]?(\d{2})(?:[-_:]?(\d{2}))?"
)


@dataclass
class VideoMetadata:
    """動画ファイルの基本メタデータ。"""

    path: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_sec: float


def parse_video_start_datetime(
    file_path: str,
    duration_sec: Optional[float] = None,
    mtime_epoch: Optional[float] = None,
) -> Tuple[datetime, str]:
    """
    動画ファイルのパス構造またはファイル名から録画開始日時を復元する。

    Returns:
        (復元されたdatetime, 復元ソース識別子 "path" | "filename" | "mtime")
    """
    # 1. ディレクトリ階層形式 (例: 20261124/12/34.mp4)
    m = _RE_DIR_TIME.search(file_path)
    if m:
        date_str, hour_str, min_str, sec_str = m.groups()
        sec_str = sec_str or "00"
        try:
            return (
                datetime.strptime(
                    f"{date_str}{hour_str}{min_str}{sec_str}", "%Y%m%d%H%M%S"
                ),
                "path",
            )
        except ValueError:
            pass

    # 2. ファイル名埋め込み日時形式 (例: cam01_20261124_123456.mp4)
    fname = os.path.basename(file_path)
    m2 = _RE_FULL_TS.search(fname)
    if m2:
        y, mo, d, h, mi, s = m2.groups()
        s = s or "00"
        try:
            return (
                datetime.strptime(f"{y}{mo}{d}{h}{mi}{s}", "%Y%m%d%H%M%S"),
                "filename",
            )
        except ValueError:
            pass

    # 3. フォールバック: ファイル更新日時（録画長が分かる場合は開始時刻を逆算）
    try:
        ep = mtime_epoch if mtime_epoch is not None else os.path.getmtime(file_path)
        mtime_dt = datetime.fromtimestamp(ep)
        if duration_sec and duration_sec > 0:
            return mtime_dt - timedelta(seconds=duration_sec), "mtime"
        return mtime_dt, "mtime"
    except Exception:
        return datetime.now(), "now"


def get_sorted_videos(folder: str) -> List[str]:
    """
    指定フォルダ配下の動画ファイルを再帰探索し、録画日時（復元優先）→パス順で安定ソートして返す。
    """
    if not folder or not os.path.isdir(folder):
        return []

    found: List[Tuple[datetime, str]] = []

    def _scan(target_dir: str) -> None:
        try:
            with os.scandir(target_dir) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            _scan(entry.path)
                        elif entry.is_file(
                            follow_symlinks=False
                        ) and entry.name.lower().endswith(VIDEO_EXTENSIONS):
                            # パス／ファイル名で日時復元できない場合のみ stat() を使って SMB 往復を削減
                            dt, src = parse_video_start_datetime(entry.path, mtime_epoch=-1.0)
                            if src == "mtime":
                                dt, _ = parse_video_start_datetime(
                                    entry.path, mtime_epoch=entry.stat().st_mtime
                                )
                            found.append((dt, entry.path))
                    except OSError:
                        continue
        except (PermissionError, FileNotFoundError, OSError):
            return

    _scan(folder)
    found.sort(key=lambda item: (item[0], item[1]))
    return [path for _, path in found]


def probe_video_metadata(video_path: str) -> Optional[VideoMetadata]:
    """先頭動画などの解像度・FPS・総フレーム数を取得する。"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0.1 or fps > 240.0:
            fps = 30.0
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = (total_f / fps) if total_f > 0 else 0.0
        return VideoMetadata(
            path=video_path,
            width=w,
            height=h,
            fps=fps,
            total_frames=total_f,
            duration_sec=duration,
        )
    finally:
        cap.release()


def iter_video_frames(
    video_path: str,
    get_interval_sec: Callable[[float], float],
    should_stop: Callable[[], bool],
    seek_threshold_frames: int = 60,
) -> Generator[Tuple[np.ndarray, float, int, int, float], None, None]:
    """
    動画を1本ずつ順次デコードし、呼び出し側の動的サンプリング間隔に即時追従してフレームを返す。

    H.264/H.265 で遅く不安定な `cap.set(POS_FRAMES)` の連打を避け、
    スキップ幅が小さい場合は軽量な `cap.grab()` で読み飛ばしてから `cap.retrieve()` する。

    Yields:
        (frame_bgr, current_sec, frame_idx, total_frames, fps)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"動画ファイルを開けませんでした: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0.1 or fps > 240.0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 最初のフレームを読み込み
        current_idx = 0
        ret, frame = cap.read()
        if not ret or frame is None:
            return

        while not should_stop():
            current_sec = current_idx / fps
            yield frame, current_sec, current_idx, total_frames, fps

            if should_stop():
                break

            # YOLO推論直後に更新された動的サンプリング間隔を即座に取得！
            interval_sec = max(0.0, float(get_interval_sec(current_sec)))
            step = 1 if interval_sec <= 0.0 else max(1, int(round(fps * interval_sec)))
            target_idx = current_idx + step

            if total_frames > 0 and target_idx >= total_frames:
                break

            skip_count = target_idx - current_idx - 1
            if skip_count == 0:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                current_idx = target_idx
            elif skip_count < seek_threshold_frames:
                # 短いジャンプは grab() でキーフレーム再デコードせずに高速スキップ
                grabbed_ok = True
                for _ in range(skip_count):
                    if should_stop():
                        return
                    if not cap.grab():
                        grabbed_ok = False
                        break
                if not grabbed_ok:
                    break
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                current_idx = target_idx
            else:
                # 長いジャンプのみシークを使用し、失敗時は順次読み取りで終了判定
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                actual_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                current_idx = actual_pos if actual_pos >= target_idx else target_idx
    finally:
        cap.release()


def format_relative_video_label(video_path: str, root_dir: str) -> str:
    """ログ・VLM メタデータ用に、ルートからの相対パス表記を返す。"""
    try:
        return str(Path(video_path).relative_to(Path(root_dir)))
    except Exception:
        return os.path.basename(video_path)
