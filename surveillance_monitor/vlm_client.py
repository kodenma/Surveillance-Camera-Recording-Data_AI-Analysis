"""LM Studio (OpenAI 互換 API) 連携クライアントおよび応答パーサー。"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse
import cv2
import numpy as np
import requests

# スレッドごとの HTTP Keep-Alive セッション再利用（連続バッチ送信時の TCP オーバーヘッド削減）
_THREAD_LOCAL = threading.local()


def _get_http_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        _THREAD_LOCAL.session = sess
    return sess


_EMBEDDING_KEYWORDS = (
    "embed",
    "embedding",
    "rerank",
    "bge-",
    "e5-",
    "gte-",
    "text-embedding",
)

# 思考ブロック除去用パターン (<think>...</think>, <|channel>thought...<channel|>)
_RE_THINK_TAG = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_RE_GEMMA_THOUGHT = re.compile(
    r"<\|channel>thought.*?<channel\|>", re.DOTALL | re.IGNORECASE
)

# 構造化出力パース用パターン（全角/半角コロン・Markdown太字・スペース揺らぎ対応）
_RE_JUDGE = re.compile(
    r"(?:\*{0,2})【\s*判定\s*】(?:\*{0,2})\s*[:：]\s*(.+)", re.IGNORECASE
)
_RE_FRAMES = re.compile(
    r"(?:\*{0,2})【\s*異常フレーム\s*】(?:\*{0,2})\s*[:：]\s*(.+)", re.IGNORECASE
)
_RE_SUMMARY = re.compile(
    r"(?:\*{0,2})【\s*概要\s*】(?:\*{0,2})\s*[:：]\s*(.+)", re.IGNORECASE
)


@dataclass
class VlmFramePayload:
    """
    VLM に送信する1フレーム分のデータとメタデータ。

    大量キュー (50件+) でもメモリを圧迫しないよう、生の numpy 画像の代わりに
    事前圧縮した JPEG バイト列 (jpeg_full_bytes / jpeg_vlm_bytes) を保持できる。
    """

    frame: Optional[np.ndarray]
    video_path: str
    rel_video_name: str
    sec: float
    actual_time_str: str
    has_person: bool
    impact_score: float
    trigger_reason: str
    jpeg_full_bytes: Optional[bytes] = None
    jpeg_vlm_bytes: Optional[bytes] = None

    @classmethod
    def from_bgr_frame(
        cls,
        frame: np.ndarray,
        video_path: str,
        rel_video_name: str,
        sec: float,
        actual_time_str: str,
        has_person: bool,
        impact_score: float,
        trigger_reason: str,
        max_img_size: int = 800,
    ) -> "VlmFramePayload":
        """生フレームを保存用・VLM用のJPEGバイト列へ即時圧縮して省メモリ Payload を生成する。"""
        ok_full, buf_full = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90]
        )
        full_bytes = buf_full.tobytes() if ok_full else None

        h, w = frame.shape[:2]
        if max(h, w) > max_img_size:
            scale = max_img_size / float(max(h, w))
            resized = cv2.resize(
                frame,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
            ok_vlm, buf_vlm = cv2.imencode(
                ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
            )
            vlm_bytes = buf_vlm.tobytes() if ok_vlm else full_bytes
        else:
            ok_vlm, buf_vlm = cv2.imencode(
                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
            )
            vlm_bytes = buf_vlm.tobytes() if ok_vlm else full_bytes

        return cls(
            frame=None,  # 生配列は保持せず即解放 (6.2MB -> 約0.35MBへ約1/18圧縮)
            video_path=video_path,
            rel_video_name=rel_video_name,
            sec=sec,
            actual_time_str=actual_time_str,
            has_person=has_person,
            impact_score=impact_score,
            trigger_reason=trigger_reason,
            jpeg_full_bytes=full_bytes,
            jpeg_vlm_bytes=vlm_bytes,
        )


@dataclass
class VlmParseResult:
    """LM Studio 応答テキストのパース結果。"""

    is_abnormal: bool
    abnormal_indices: List[int]  # 1-based, 重複なし昇順
    summary: str
    clean_text: str
    raw_text: str


def normalize_lm_endpoints(raw_url: str) -> Tuple[str, str]:
    """
    入力された任意の LM Studio URL から (chat_completions_url, models_url) を正規化して返す。

    例:
      - http://localhost:1234 -> .../v1/chat/completions, .../v1/models
      - http://localhost:1234/v1 -> .../v1/chat/completions, .../v1/models
      - http://localhost:1234/v1/chat/completions -> そのまま, .../v1/models
    """
    cleaned = (raw_url or "http://localhost:1234/v1/chat/completions").strip().rstrip("/")
    parsed = urlparse(cleaned)
    if not parsed.scheme:
        cleaned = "http://" + cleaned
        parsed = urlparse(cleaned)

    path = parsed.path.rstrip("/")
    origin = f"{parsed.scheme}://{parsed.netloc}"

    if path.endswith("/v1/chat/completions"):
        base_v1 = origin + path[: -len("/chat/completions")]
    elif path.endswith("/chat/completions"):
        base_v1 = origin + path[: -len("/chat/completions")]
    elif path.endswith("/v1/models"):
        base_v1 = origin + path[: -len("/models")]
    elif path.endswith("/v1"):
        base_v1 = origin + path
    elif not path:
        base_v1 = origin + "/v1"
    else:
        base_v1 = origin + path + "/v1"

    return f"{base_v1}/chat/completions", f"{base_v1}/models"


def is_likely_embedding_model(model_id: str) -> bool:
    """埋め込み専用モデルやリランカーモデルかどうかをIDから推定する。"""
    low = (model_id or "").lower()
    return any(kw in low for kw in _EMBEDDING_KEYWORDS)


def fetch_lm_models(
    raw_url: str, timeout: float = 8.0
) -> Tuple[List[str], List[str], Optional[str]]:
    """
    LM Studio `/v1/models` からロード中のモデル一覧を取得する。

    Returns:
        (チャット/VLM候補リスト, 全モデルリスト, エラーメッセージまたはNone)
    """
    _, models_url = normalize_lm_endpoints(raw_url)
    try:
        res = _get_http_session().get(models_url, timeout=timeout)
        if res.status_code != 200:
            return [], [], f"HTTP {res.status_code}: {res.text[:200]}"
        data = res.json().get("data", [])
        all_ids = [str(item.get("id", "")).strip() for item in data if item.get("id")]
        vlm_ids = [mid for mid in all_ids if not is_likely_embedding_model(mid)]
        return vlm_ids, all_ids, None
    except Exception as exc:
        return [], [], str(exc)


def _post_chat_with_thinking_fallback(
    chat_url: str,
    payload: Dict[str, Any],
    disable_thinking: bool,
    timeout: float,
) -> requests.Response:
    """
    思考抑制 (reasoning_effort='none') 付きで送信し、サーバーが非対応(400)の場合のみ自動再送する。
    """
    sess = _get_http_session()
    if disable_thinking:
        fast_payload = dict(payload)
        fast_payload["reasoning_effort"] = "none"
        res = sess.post(chat_url, json=fast_payload, timeout=timeout)
        if res.status_code != 400:
            return res
    return sess.post(chat_url, json=payload, timeout=timeout)


def test_lm_connection(
    raw_url: str,
    model_id: str,
    timeout: float = 30.0,
    disable_thinking: bool = True,
) -> Tuple[bool, str, float]:
    """
    LM Studio への2段階疎通テスト（/v1/models 生存確認 -> 最小 chat/completions テスト）。

    Returns:
        (成功フラグ, メッセージ, レイテンシms)
    """
    chat_url, models_url = normalize_lm_endpoints(raw_url)
    t0 = time.perf_counter()

    # Step 1: /v1/models 確認
    vlm_ids, all_ids, err = fetch_lm_models(raw_url, timeout=min(8.0, timeout))
    if err:
        return False, f"サーバー接続失敗 ({models_url}): {err}", 0.0
    if not all_ids:
        return False, "LM Studio サーバーには接続できましたが、ロード中のモデルがありません。", 0.0

    target_model = (model_id or "").strip()
    if not target_model and vlm_ids:
        target_model = vlm_ids[0]

    # Step 2: 実際の推論疎通テスト
    payload: Dict[str, Any] = {
        "model": target_model,
        "messages": [{"role": "user", "content": "OKとだけ1語で返答してください。"}],
        "temperature": 0.0,
        "max_tokens": 32,
    }
    try:
        res = _post_chat_with_thinking_fallback(
            chat_url, payload, disable_thinking=disable_thinking, timeout=timeout
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if res.status_code == 200:
            body = res.json()
            msg = body.get("choices", [{}])[0].get("message", {})
            reply = (msg.get("content") or msg.get("reasoning_content") or "").strip()
            preview = reply.replace("\n", " ")[:60]
            return (
                True,
                f"接続成功 (モデル: {target_model}, 応答: '{preview}', {elapsed_ms:.0f}ms)",
                elapsed_ms,
            )
        return (
            False,
            f"API応答エラー HTTP {res.status_code}: {res.text[:250]}",
            elapsed_ms,
        )
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return False, f"通信エラー: {exc}", elapsed_ms


def _strip_markdown_noise(text: str) -> str:
    return re.sub(r"[*_`]+", "", text).strip()


def parse_vlm_response(raw_text: str, batch_len: int) -> VlmParseResult:
    """
    VLM 応答テキストから思考ブロックを除去し、異常判定・該当フレーム番号・概要を堅牢に抽出する。
    """
    raw = raw_text or ""
    clean = _RE_THINK_TAG.sub("", raw)
    clean = _RE_GEMMA_THOUGHT.sub("", clean).strip()
    if not clean:
        # 思考タグ内のみで終わった場合のフォールバック
        clean = raw.strip()

    # 1. 判定行の抽出
    is_abnormal = False
    judge_match = _RE_JUDGE.search(clean)
    if judge_match:
        val = _strip_markdown_noise(judge_match.group(1))
        has_yes = ("異常あり" in val) or ("异常あり" in val) or ("異常有" in val)
        has_no = ("異常なし" in val) or ("異常無" in val) or ("正常" in val)
        # "異常あり (または 異常なし)" のようなプロンプト復唱ではなく明確な異常あり判定
        if has_yes and not has_no:
            is_abnormal = True
        elif has_yes and has_no:
            is_abnormal = val.find("異常あり") < val.find("異常なし")
    else:
        # フォーマット崩れ時のフォールバック判定
        first_lines = "\n".join(clean.splitlines()[:5])
        if ("異常あり" in first_lines or "异常あり" in first_lines) and (
            "異常なし" not in first_lines
        ):
            is_abnormal = True

    # 2. 異常フレーム番号の抽出（重複除去・昇順ソート・範囲チェック）
    abnormal_indices: List[int] = []
    if is_abnormal and batch_len > 0:
        frames_match = _RE_FRAMES.search(clean)
        if frames_match:
            fval = _strip_markdown_noise(frames_match.group(1))
            low = fval.lower()
            if any(k in low for k in ("all", "すべて", "全て", "全部")):
                abnormal_indices = list(range(1, batch_len + 1))
            elif any(k in low for k in ("なし", "none", "該当なし", "無し")):
                abnormal_indices = []
            else:
                seen = set()
                for num_str in re.findall(r"\d+", fval):
                    n = int(num_str)
                    if 1 <= n <= batch_len and n not in seen:
                        seen.add(n)
                        abnormal_indices.append(n)
                abnormal_indices.sort()
        if not abnormal_indices:
            # 異常あり判定なのにフレーム番号指定がパースできない場合は証拠保全のため全フレーム保存
            abnormal_indices = list(range(1, batch_len + 1))

    # 3. 概要の抽出
    summary = ""
    sum_match = _RE_SUMMARY.search(clean)
    if sum_match:
        summary = _strip_markdown_noise(sum_match.group(1))
    else:
        # フォールバック：改行をスペース化して先頭120文字
        summary = " ".join(clean.split())[:120]

    return VlmParseResult(
        is_abnormal=is_abnormal,
        abnormal_indices=abnormal_indices,
        summary=summary,
        clean_text=clean,
        raw_text=raw,
    )


def analyze_frames_batch(
    batch_items: Sequence[VlmFramePayload],
    raw_url: str,
    model_id: str,
    prompt_text: str,
    max_tokens: int = 1024,
    max_img_size: int = 800,
    timeout: float = 180.0,
    disable_thinking: bool = True,
) -> Tuple[Optional[VlmParseResult], Optional[str], float]:
    """
    複数フレームに番号・撮影時刻・YOLO検知メタデータを付与して LM Studio VLM へ送信し解析する。

    Returns:
        (VlmParseResult または None, エラーメッセージ または None, 所要時間秒)
    """
    if not batch_items:
        return None, "送信対象フレームが空です。", 0.0

    chat_url, _ = normalize_lm_endpoints(raw_url)
    content_list: List[Dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"{prompt_text}\n\n"
                f"以下、時系列順に {len(batch_items)} 枚の画像を提示します。"
            ),
        }
    ]

    for idx, item in enumerate(batch_items, 1):
        if item.jpeg_vlm_bytes is not None:
            raw_jpg = item.jpeg_vlm_bytes
        elif item.frame is not None:
            h, w = item.frame.shape[:2]
            if max(h, w) > max_img_size:
                scale = max_img_size / float(max(h, w))
                resized = cv2.resize(
                    item.frame,
                    (max(1, int(w * scale)), max(1, int(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                resized = item.frame
            ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not ok:
                continue
            raw_jpg = buf.tobytes()
        else:
            continue
        b64 = base64.b64encode(raw_jpg).decode("ascii")

        content_list.append(
            {
                "type": "text",
                "text": (
                    f"[画像 {idx}] 撮影日時: {item.actual_time_str} / "
                    f"動画: {item.rel_video_name} ({item.sec:.1f}s) / "
                    f"一次検知: {item.trigger_reason}"
                ),
            }
        )
        content_list.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            }
        )

    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": content_list}],
        "temperature": 0.1,
        "max_tokens": int(max_tokens),
    }

    t0 = time.perf_counter()
    try:
        res = _post_chat_with_thinking_fallback(
            chat_url, payload, disable_thinking=disable_thinking, timeout=timeout
        )
        elapsed = time.perf_counter() - t0
        if res.status_code != 200:
            err_body = res.text.strip().replace("\n", " ")[:400]
            return None, f"HTTP {res.status_code}: {err_body}", elapsed

        body = res.json()
        choices = body.get("choices") or []
        if not choices:
            return None, f"空の応答が返りました: {str(body)[:200]}", elapsed

        message = choices[0].get("message") or {}
        content = (message.get("content") or "").strip()
        reasoning = (message.get("reasoning_content") or "").strip()
        raw_text = content if content else reasoning
        if not raw_text:
            return None, "AI から空のテキストが返りました（max_tokens 不足の可能性があります）。", elapsed

        parsed = parse_vlm_response(raw_text, len(batch_items))
        return parsed, None, elapsed
    except requests.exceptions.Timeout:
        return None, f"LM Studio タイムアウト ({timeout:.0f}秒超過)", time.perf_counter() - t0
    except Exception as exc:
        return None, f"通信例外: {exc}", time.perf_counter() - t0
