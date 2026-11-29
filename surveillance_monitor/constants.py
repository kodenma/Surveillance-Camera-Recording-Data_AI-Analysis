"""アプリケーション全体で使用する定数・デフォルト値定義。"""

APP_TITLE = "防犯カメラ AI 異常検知システム (YOLO + LM Studio)"
APP_VERSION = "2.0.1"
GITHUB_URL = "https://github.com/kodenma/Surveillance-Camera-Recording-Data_AI-Analysis"

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mkv", ".mov", ".m4v", ".ts")

# COCO データセット全 80 クラス（カテゴリ別）
COCO_CLASSES_BY_CATEGORY = {
    "人物・人": [
        "person",
    ],
    "乗り物・交通": [
        "bicycle",
        "car",
        "motorcycle",
        "airplane",
        "bus",
        "train",
        "truck",
        "boat",
    ],
    "道路・屋外設備": [
        "traffic light",
        "fire hydrant",
        "stop sign",
        "parking meter",
        "bench",
    ],
    "動物": [
        "bird",
        "cat",
        "dog",
        "horse",
        "sheep",
        "cow",
        "elephant",
        "bear",
        "zebra",
        "giraffe",
    ],
    "持ち物・衣類": [
        "backpack",
        "umbrella",
        "handbag",
        "tie",
        "suitcase",
    ],
    "スポーツ・道具": [
        "frisbee",
        "skis",
        "snowboard",
        "sports ball",
        "kite",
        "baseball bat",
        "baseball glove",
        "skateboard",
        "surfboard",
        "tennis racket",
    ],
    "飲食・キッチン": [
        "bottle",
        "wine glass",
        "cup",
        "fork",
        "knife",
        "spoon",
        "bowl",
        "banana",
        "apple",
        "sandwich",
        "orange",
        "broccoli",
        "carrot",
        "hot dog",
        "pizza",
        "donut",
        "cake",
    ],
    "家具・家電・身の回り品": [
        "chair",
        "couch",
        "potted plant",
        "bed",
        "dining table",
        "toilet",
        "tv",
        "laptop",
        "mouse",
        "remote",
        "keyboard",
        "cell phone",
        "microwave",
        "oven",
        "toaster",
        "sink",
        "refrigerator",
        "book",
        "clock",
        "vase",
        "scissors",
        "teddy bear",
        "hair drier",
        "toothbrush",
    ],
}

ALL_COCO_CLASSES = [
    cls_name
    for cls_list in COCO_CLASSES_BY_CATEGORY.values()
    for cls_name in cls_list
]

DEFAULT_TARGET_CLASSES = ["person", "car", "motorcycle", "bicycle"]

# 人物とみなすクラス名（滞留監視・重み付け用）
PERSON_CLASS_NAMES = {"person", "human", "pedestrian"}

# 推奨YOLOモデル一覧（YOLO26 フルラインナップ + 従来互換モデル）
DEFAULT_YOLO_MODELS = [
    "自動",
    "yolo26n.pt",
    "yolo26s.pt",
    "yolo26m.pt",
    "yolo26l.pt",
    "yolo26x.pt",
    "yolo11s.pt",
    "yolo11n.pt",
    "yolov8s.pt",
]

# OpenVINO 量子化モード選択肢
OPENVINO_PRECISION_OPTIONS = [
    "FP16 (推奨・高速/高精度)",
    "FP32 (標準)",
    "INT8 (要nncf・省メモリ)",
]

# 動作環境チェック用の必須パッケージマッピング
REQUIRED_PACKAGES = {
    "customtkinter": "customtkinter",
    "cv2": "opencv-python",
    "ultralytics": "ultralytics",
    "openvino": "openvino",
    "psutil": "psutil",
    "requests": "requests",
    "torch": "torch",
    "numpy": "numpy",
    "PIL": "pillow",
}

DEFAULT_LM_URL = "http://localhost:1234/v1/chat/completions"
DEFAULT_LM_MODEL = "google/gemma-4-e4b"

DEFAULT_AI_PROMPT = (
    "定点防犯カメラの時系列画像を解析してください。各画像の直前に番号と撮影日時を記載しています。\n"
    "【確認手順】\n"
    "1. 人物・車両・動物などの出現、移動、立ち止まり（滞留）を時系列で確認する。\n"
    "2. 敷地内への侵入、不審な行動（覗き込み・物色・長時間の滞留）、事故・危険物などの「異常」があるか判定する。\n"
    "   ※単なる公道の通過車両や、駐車したまま動かない車両のみの場合は「異常なし」と判定してください。\n\n"
    "※余計な前置きや長い説明は省き、必ず以下の3行形式のみで簡潔に出力してください（概要は60文字以内）：\n"
    "【判定】: 異常あり (または 異常なし)\n"
    "【異常フレーム】: 1, 5 (異常ありの場合のみ該当する画像番号を半角数字カンマ区切り、異常なしなら なし)\n"
    "【概要】: (簡潔な理由)"
)
