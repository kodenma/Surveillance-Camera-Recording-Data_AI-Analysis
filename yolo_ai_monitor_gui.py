"""防犯カメラ AI 異常検知システム エントリポイント（GUI / CLI 両対応・PyInstaller安全起動対応）。"""

from __future__ import annotations

import argparse
import multiprocessing
import sys
import traceback

from surveillance_monitor.system_utils import (
    ensure_stdio_for_windowed_exe,
    report_fatal_startup_error,
)


def _run_cli(args: argparse.Namespace) -> int:
    from surveillance_monitor.config import AppConfig
    from surveillance_monitor.constants import DEFAULT_TARGET_CLASSES
    from surveillance_monitor.pipeline import AnalysisPipeline
    from surveillance_monitor.system_utils import detect_hardware_devices

    devices, default_dev, notes = detect_hardware_devices()
    print("=== 検出されたデバイス ===")
    for dev in devices:
        if dev.available:
            mark = "*" if dev.key == default_dev.key else " "
            print(f" [{mark}] {dev.key:<10} | {dev.label} | device='{dev.device_arg}' | {dev.detail}")
        else:
            print(f" [未導入] {dev.key:<10} | {dev.label} | {dev.detail}")
    for note in notes:
        print(f"  ※ {note}")

    by_key = {d.key.lower(): d for d in devices if d.available}
    uninstalled_by_key = {d.key.lower(): d for d in devices if not d.available}
    selected_devs = []
    raw_dev_spec = (args.devices or args.device or "").strip()
    if raw_dev_spec:
        for token in raw_dev_spec.split(","):
            key = token.strip().lower()
            if not key:
                continue
            if key in by_key:
                if by_key[key] not in selected_devs:
                    selected_devs.append(by_key[key])
            elif key in uninstalled_by_key:
                print(
                    f"❌ デバイス '{key}' ({uninstalled_by_key[key].label}) は未導入です。"
                    "GUIの「環境・情報」タブまたはデバイスボタンからオンデマンド導入してください。"
                )
                return 2
            else:
                print(f"❌ 不明なデバイス指定 '{key}'。有効値: {', '.join(by_key.keys())}")
                return 2
    if not selected_devs:
        selected_devs = [default_dev]

    target_classes = (
        [c.strip() for c in args.classes.split(",") if c.strip()]
        if args.classes is not None
        else list(DEFAULT_TARGET_CLASSES)
    )

    cfg = AppConfig(
        video_dir=args.video_dir,
        save_dir=args.save_dir,
        device_label=selected_devs[0].label,
        selected_device_keys=[d.key for d in selected_devs],
        yolo_model=args.model,
        openvino_precision=args.precision,
        target_classes=target_classes,
        base_yolo_conf=args.conf,
        normal_interval_sec=args.normal_interval,
        high_interval_sec=args.high_interval,
        vlm_batch_size=args.batch_size,
        vlm_queue_max_size=args.queue_size,
        lm_url=args.lm_url,
        lm_model=args.lm_model,
        max_tokens=args.max_tokens,
        disable_thinking=not args.enable_thinking,
        ignore_static_objects=not args.no_static_filter,
        save_person_on_normal=args.save_person_on_normal,
        debug_mode=args.debug,
    )

    pipeline = AnalysisPipeline(
        config=cfg,
        hw_devices=selected_devs,
        on_log=lambda m: print(m, flush=True),
        on_debug=(lambda m: print(f"[DEBUG] {m}", flush=True)) if args.debug else None,
        max_videos=args.max_videos,
    )
    stats = pipeline.run()
    return 0 if stats.vlm_errors == 0 else 1


def main() -> int:
    ensure_stdio_for_windowed_exe()

    parser = argparse.ArgumentParser(
        description="防犯カメラ AI 異常検知システム (YOLO + LM Studio)"
    )
    parser.add_argument("--cli", action="store_true", help="GUIを起動せずCLIモードで解析を実行")
    parser.add_argument("--video-dir", default="", help="動画フォルダパス")
    parser.add_argument("--save-dir", default="", help="保存フォルダパス")
    parser.add_argument(
        "--device",
        default="",
        help="単体デバイスキー (cuda / ov_gpu / ov_npu / ov_cpu / torch_cpu)",
    )
    parser.add_argument(
        "--devices",
        default="",
        help="複数並列デバイスキーをカンマ区切りで指定 (例: ov_npu,ov_gpu,cuda)",
    )
    parser.add_argument("--model", default="自動", help="YOLOモデル名またはパス")
    parser.add_argument(
        "--precision", default="FP16 (推奨・高速/高精度)", help="OpenVINO精度 (FP16/FP32/INT8)"
    )
    parser.add_argument("--classes", default=None, help="検出クラス (カンマ区切り、空文字で全クラス)")
    parser.add_argument("--conf", type=float, default=0.50, help="YOLO信頼度閾値")
    parser.add_argument("--normal-interval", type=float, default=0.5, help="通常時サンプリング間隔(秒)")
    parser.add_argument("--high-interval", type=float, default=0.2, help="検知時サンプリング間隔(秒)")
    parser.add_argument("--batch-size", type=int, default=10, help="VLM 1回最大バッチ送信枚数 (既定: 10)")
    parser.add_argument("--queue-size", type=int, default=50, help="AI処理待ちキュー上限件数 (既定: 50)")
    parser.add_argument("--lm-url", default="http://localhost:1234/v1/chat/completions")
    parser.add_argument("--lm-model", default="google/gemma-4-e4b")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-videos", type=int, default=None, help="処理する最大動画数（デバッグ用）")
    parser.add_argument("--enable-thinking", action="store_true", help="AIの思考モードを有効化（既定は高速化のため抑制）")
    parser.add_argument("--no-static-filter", action="store_true", help="静止物体フィルタを無効化")
    parser.add_argument("--save-person-on-normal", action="store_true", help="異常なしでも人物を保存")
    parser.add_argument("--debug", action="store_true", help="デバッグログを出力")

    args, _unknown = parser.parse_known_args()
    if args.cli:
        return _run_cli(args)

    from surveillance_monitor.gui import run_gui

    run_gui()
    return 0


if __name__ == "__main__":
    # PyInstaller Windows EXE でのマルチプロセス再帰起動・フリーズ防止に必須
    multiprocessing.freeze_support()
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException as exc:
        report_fatal_startup_error(exc, traceback.format_exc())
        sys.exit(1)
