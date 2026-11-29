"""保存された異常/人物画像のプレビュー再生タブ（タブ選択中のみ動作し非選択時は完全ゼロ負荷）。"""

from __future__ import annotations

import csv
import io
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional
import customtkinter as ctk
from PIL import Image

from .system_utils import open_folder_in_explorer

UI_FONT = "Yu Gothic UI"
MONO_FONT = "Consolas"
_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


class ImagePreviewTab(ctk.CTkFrame):
    """
    保存フォルダ内の検知画像をスライドショー再生・検索できるプレビューコンポーネント。

    - `activate()` が呼ばれている（タブ選択中）間のみ画像読み込み・再生タイマー・自動追従を行う。
    - `deactivate()` が呼ばれたら全タイマー停止＋保持中の画像メモリを即座に解放し、解析負荷への影響をゼロにする。
    """

    def __init__(
        self,
        parent,
        get_save_dir: Callable[[], str],
    ) -> None:
        super().__init__(parent, fg_color="transparent")
        self._get_save_dir = get_save_dir

        self._is_active = False
        self._is_playing = False
        self._play_after_id: Optional[str] = None
        self._resize_after_id: Optional[str] = None
        self._reload_after_id: Optional[str] = None
        self._pending_follow: bool = False

        self._all_images: List[Path] = []
        self._filtered_images: List[Path] = []
        self._csv_meta: Dict[str, Dict[str, str]] = {}
        self._current_idx: int = -1
        self._last_selected_name: Optional[str] = None
        self._current_ctk_img: Optional[ctk.CTkImage] = None
        self._updating_slider = False

        self._build_ui()

    def _build_ui(self) -> None:
        # 1. 上部コントロールバー
        top_bar = ctk.CTkFrame(self)
        top_bar.pack(fill="x", padx=8, pady=(6, 4))

        self.seg_filter = ctk.CTkSegmentedButton(
            top_bar,
            values=["すべて", "異常のみ", "人物のみ"],
            command=self._on_filter_changed,
            width=210,
        )
        self.seg_filter.set("すべて")
        self.seg_filter.pack(side="left", padx=(8, 10), pady=6)

        ctk.CTkButton(top_bar, text="⏮", width=36, fg_color="#475569", command=self._go_first).pack(
            side="left", padx=2, pady=6
        )
        ctk.CTkButton(top_bar, text="◀", width=36, fg_color="#475569", command=self._go_prev).pack(
            side="left", padx=2, pady=6
        )
        self.btn_play = ctk.CTkButton(
            top_bar,
            text="▶ 再生",
            width=88,
            fg_color="#16A34A",
            hover_color="#15803D",
            font=(UI_FONT, 12, "bold"),
            command=self._toggle_play,
        )
        self.btn_play.pack(side="left", padx=4, pady=6)
        ctk.CTkButton(top_bar, text="▶", width=36, fg_color="#475569", command=self._go_next).pack(
            side="left", padx=2, pady=6
        )
        ctk.CTkButton(top_bar, text="⏭", width=36, fg_color="#475569", command=self._go_last).pack(
            side="left", padx=(2, 10), pady=6
        )

        ctk.CTkLabel(top_bar, text="間隔:", font=(UI_FONT, 11)).pack(side="left", padx=(0, 4))
        self.combo_interval = ctk.CTkOptionMenu(
            top_bar, values=["0.5秒", "1.0秒", "2.0秒", "3.0秒"], width=78
        )
        self.combo_interval.set("1.0秒")
        self.combo_interval.pack(side="left", padx=(0, 10), pady=6)

        self.chk_auto_follow_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            top_bar,
            text="新着自動追従",
            variable=self.chk_auto_follow_var,
            font=(UI_FONT, 11),
            width=20,
        ).pack(side="left", padx=(0, 8), pady=6)

        ctk.CTkButton(
            top_bar,
            text="🔄 再読込",
            width=78,
            fg_color="#0284C7",
            command=lambda: self.reload_list(jump_to_latest=False),
        ).pack(side="right", padx=(4, 8), pady=6)

        ctk.CTkButton(
            top_bar,
            text="🔍 拡大",
            width=68,
            fg_color="#475569",
            command=self._open_current_external,
        ).pack(side="right", padx=2, pady=6)

        # 2. 中央画像キャンバス
        self.canvas_frame = ctk.CTkFrame(self, fg_color="#0B1120")
        self.canvas_frame.pack(fill="both", expand=True, padx=8, pady=4)
        self.canvas_frame.bind("<Configure>", self._on_canvas_resized)

        self.lbl_image = ctk.CTkLabel(
            self.canvas_frame,
            text="保存フォルダに画像がありません。\n解析を実行すると、保存された異常/人物画像がここでプレビュー再生できます。",
            text_color="#94A3B8",
            font=(UI_FONT, 13),
        )
        self.lbl_image.pack(fill="both", expand=True, padx=8, pady=8)

        # 3. 下部シークバー & メタデータ表示
        bottom_bar = ctk.CTkFrame(self)
        bottom_bar.pack(fill="x", padx=8, pady=(4, 6))

        slider_row = ctk.CTkFrame(bottom_bar, fg_color="transparent")
        slider_row.pack(fill="x", padx=10, pady=(6, 2))

        self.lbl_counter = ctk.CTkLabel(
            slider_row, text="0 / 0 枚", width=96, anchor="w", font=(MONO_FONT, 11, "bold")
        )
        self.lbl_counter.pack(side="left")

        self.slider = ctk.CTkSlider(
            slider_row, from_=0, to=1, number_of_steps=1, command=self._on_slider_moved
        )
        self.slider.set(0)
        self.slider.configure(state="disabled")
        self.slider.pack(side="left", fill="x", expand=True, padx=8)

        self.lbl_badge = ctk.CTkLabel(
            slider_row,
            text="待機中",
            width=84,
            fg_color="#334155",
            corner_radius=6,
            font=(UI_FONT, 11, "bold"),
        )
        self.lbl_badge.pack(side="right")

        self.lbl_meta = ctk.CTkLabel(
            bottom_bar,
            text="ファイル: -- | 撮影日時: -- | AI概要: --",
            anchor="w",
            justify="left",
            wraplength=860,
            font=(UI_FONT, 11),
            text_color="#E2E8F0",
        )
        self.lbl_meta.pack(fill="x", padx=10, pady=(2, 6))

    # --------------------------------------------------
    # タブ表示 / 非表示ライフサイクル（非選択時完全ゼロ負荷・ゼロ保持）
    # --------------------------------------------------
    def activate(self) -> None:
        """画像プレビュータブが選択されたときにのみ呼び出される。"""
        self._is_active = True
        self.reload_list(jump_to_latest=(self._last_selected_name is None))

    def deactivate(self) -> None:
        """別タブへ切り替わった瞬間に全タイマー停止＆画像・CSVメモリを完全解放する。"""
        self._is_active = False
        self._stop_play()
        if self._resize_after_id is not None:
            try:
                self.after_cancel(self._resize_after_id)
            except Exception:
                pass
            self._resize_after_id = None
        if self._reload_after_id is not None:
            try:
                self.after_cancel(self._reload_after_id)
            except Exception:
                pass
            self._reload_after_id = None
        # 描画中の大きな画像参照および一覧・CSVキャッシュを即座に全解放
        self._current_ctk_img = None
        self._all_images.clear()
        self._filtered_images.clear()
        self._csv_meta.clear()
        self._current_idx = -1
        try:
            self.lbl_image.configure(image=None, text="")
        except Exception:
            pass

    def notify_new_image(self, image_path: Path) -> None:
        """
        パイプラインから新規画像保存の通知を受ける。
        タブが非選択なら一切何もしない（完全ゼロ負荷）。
        選択中でも連続保存時は 150ms デバウンスして I/O 負荷を抑える。
        """
        if not self._is_active:
            return
        follow = bool(self.chk_auto_follow_var.get()) and (not self._is_playing)
        self._pending_follow = self._pending_follow or follow
        if self._reload_after_id is None:
            self._reload_after_id = self.after(150, self._flush_debounced_reload)

    def _flush_debounced_reload(self) -> None:
        self._reload_after_id = None
        follow = self._pending_follow
        self._pending_follow = False
        if self._is_active:
            self.reload_list(jump_to_latest=follow)

    # --------------------------------------------------
    # 画像リスト＆CSVメタデータ読み込み
    # --------------------------------------------------
    def reload_list(self, jump_to_latest: bool = False) -> None:
        if not self._is_active:
            return

        save_dir_str = self._get_save_dir().strip()
        prev_selected_name: Optional[str] = (
            self._filtered_images[self._current_idx].name
            if 0 <= self._current_idx < len(self._filtered_images)
            else self._last_selected_name
        )

        self._all_images.clear()
        self._csv_meta.clear()

        if save_dir_str and os.path.isdir(save_dir_str):
            save_path = Path(save_dir_str)
            try:
                imgs = [
                    p
                    for p in save_path.iterdir()
                    if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
                ]
                imgs.sort(key=lambda p: p.name)
                self._all_images = imgs
            except Exception:
                self._all_images = []

            csv_path = save_path / "detection_log.csv"
            if csv_path.is_file():
                try:
                    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
                        reader = csv.DictReader(f)
                        for row in reader:
                            fname = (row.get("保存画像ファイル名") or "").strip()
                            if fname:
                                self._csv_meta[fname] = row
                except Exception:
                    pass

        self._apply_filter(prev_selected_name=prev_selected_name, jump_to_latest=jump_to_latest)

    def _on_filter_changed(self, _value: str) -> None:
        if not self._is_active:
            return
        self._stop_play()
        self._apply_filter(prev_selected_name=None, jump_to_latest=True)

    def _apply_filter(
        self, prev_selected_name: Optional[str], jump_to_latest: bool
    ) -> None:
        mode = self.seg_filter.get()
        if mode == "異常のみ":
            filtered = [p for p in self._all_images if p.name.upper().startswith("ABNORMAL_")]
        elif mode == "人物のみ":
            filtered = [p for p in self._all_images if p.name.upper().startswith("PERSON_")]
        else:
            filtered = list(self._all_images)

        self._filtered_images = filtered
        count = len(filtered)

        if count == 0:
            self._current_idx = -1
            self._current_ctk_img = None
            self.slider.configure(state="disabled")
            self.lbl_counter.configure(text="0 / 0 枚")
            self.lbl_badge.configure(text="画像なし", fg_color="#334155")
            self.lbl_meta.configure(text="ファイル: -- | 撮影日時: -- | AI概要: --")
            self.lbl_image.configure(
                image=None,
                text="表示対象の画像がありません。\n保存フォルダを設定して解析を実行すると、保存画像がここで再生できます。",
            )
            return

        if count == 1:
            self.slider.configure(from_=0, to=1, number_of_steps=1, state="disabled")
        else:
            self.slider.configure(
                from_=0, to=count - 1, number_of_steps=count - 1, state="normal"
            )

        matched_idx = -1
        if prev_selected_name:
            for i, p in enumerate(filtered):
                if p.name == prev_selected_name:
                    matched_idx = i
                    break

        if jump_to_latest:
            target = count - 1
        elif matched_idx >= 0:
            target = matched_idx
        elif 0 <= self._current_idx < count:
            target = self._current_idx
        else:
            target = count - 1

        self._show_index(target)

    # --------------------------------------------------
    # 画像描画（日本語パス対応・ファイルロック無し・自動リサイズ）
    # --------------------------------------------------
    def _show_index(self, idx: int) -> None:
        if not self._is_active or not self._filtered_images:
            return
        count = len(self._filtered_images)
        idx = max(0, min(count - 1, idx))
        self._current_idx = idx
        img_path = self._filtered_images[idx]
        self._last_selected_name = img_path.name

        self._updating_slider = True
        try:
            self.slider.set(idx)
        except Exception:
            pass
        self._updating_slider = False
        self.lbl_counter.configure(text=f"{idx + 1} / {count} 枚")

        # バッジ＆CSVメタデータ
        meta = self._csv_meta.get(img_path.name, {})
        ev_type = (meta.get("イベント種別") or "").upper()
        if not ev_type:
            ev_type = "ABNORMAL" if img_path.name.upper().startswith("ABNORMAL_") else "PERSON"
        if ev_type == "ABNORMAL":
            self.lbl_badge.configure(text="⚠ 異常あり", fg_color="#DC2626")
        else:
            self.lbl_badge.configure(text="👤 人物検知", fg_color="#0284C7")

        dt_str = meta.get("実際の撮影日時") or "--"
        summary = meta.get("AI概要") or "（CSVログ情報なし）"
        trigger = meta.get("検知トリガー詳細") or ""
        meta_line = f"ファイル: {img_path.name}  |  撮影日時: {dt_str}\nAI概要: {summary}"
        if trigger:
            meta_line += f"\n検知詳細: {trigger}"
        self.lbl_meta.configure(text=meta_line)

        # 画像ロード＆キャンバス寸法に合わせてアスペクト比維持リサイズ
        try:
            raw_bytes = img_path.read_bytes()
            with Image.open(io.BytesIO(raw_bytes)) as pil_im:
                pil_rgb = pil_im.convert("RGB")
                iw, ih = pil_rgb.size

                cw = max(320, self.canvas_frame.winfo_width() - 24)
                ch = max(200, self.canvas_frame.winfo_height() - 24)
                scale = min(cw / float(max(1, iw)), ch / float(max(1, ih)), 1.0)
                dw = max(1, int(iw * scale))
                dh = max(1, int(ih * scale))

                resized = pil_rgb.resize((dw, dh), Image.Resampling.BILINEAR)
                ctk_img = ctk.CTkImage(light_image=resized, dark_image=resized, size=(dw, dh))
                self._current_ctk_img = ctk_img
                self.lbl_image.configure(image=ctk_img, text="")
        except Exception as exc:
            self._current_ctk_img = None
            self.lbl_image.configure(image=None, text=f"画像の読み込みに失敗しました:\n{img_path.name}\n({exc})")

    def _on_canvas_resized(self, _event=None) -> None:
        if not self._is_active or self._current_idx < 0:
            return
        if self._resize_after_id is not None:
            try:
                self.after_cancel(self._resize_after_id)
            except Exception:
                pass
        self._resize_after_id = self.after(120, self._rerender_current)

    def _rerender_current(self) -> None:
        self._resize_after_id = None
        if self._is_active:
            try:
                wrap_w = max(420, self.canvas_frame.winfo_width() - 36)
                self.lbl_meta.configure(wraplength=wrap_w)
            except Exception:
                pass
            if 0 <= self._current_idx < len(self._filtered_images):
                self._show_index(self._current_idx)

    # --------------------------------------------------
    # 再生 / ナビゲーション操作
    # --------------------------------------------------
    def _on_slider_moved(self, val: float) -> None:
        if self._updating_slider or not self._is_active:
            return
        self._show_index(int(round(val)))

    def _go_first(self) -> None:
        self._stop_play()
        if self._filtered_images:
            self._show_index(0)

    def _go_last(self) -> None:
        self._stop_play()
        if self._filtered_images:
            self._show_index(len(self._filtered_images) - 1)

    def _go_prev(self) -> None:
        self._stop_play()
        if self._filtered_images:
            self._show_index((self._current_idx - 1) % len(self._filtered_images))

    def _go_next(self) -> None:
        self._stop_play()
        if self._filtered_images:
            self._show_index((self._current_idx + 1) % len(self._filtered_images))

    def _toggle_play(self) -> None:
        if not self._is_active:
            return
        if self._is_playing:
            self._stop_play()
        else:
            if not self._filtered_images:
                self.reload_list(jump_to_latest=False)
            if not self._filtered_images:
                return
            self._is_playing = True
            self.btn_play.configure(text="⏸ 停止", fg_color="#D97706", hover_color="#B45309")
            # 末尾にいたら先頭から再生開始
            if self._current_idx >= len(self._filtered_images) - 1:
                self._show_index(0)
            self._schedule_next_slide()

    def _stop_play(self) -> None:
        self._is_playing = False
        if self._play_after_id is not None:
            try:
                self.after_cancel(self._play_after_id)
            except Exception:
                pass
            self._play_after_id = None
        try:
            self.btn_play.configure(text="▶ 再生", fg_color="#16A34A", hover_color="#15803D")
        except Exception:
            pass

    def _schedule_next_slide(self) -> None:
        if not self._is_active or not self._is_playing:
            return
        txt = self.combo_interval.get().replace("秒", "").strip()
        try:
            sec = float(txt)
        except ValueError:
            sec = 1.0
        delay_ms = max(200, int(sec * 1000))
        self._play_after_id = self.after(delay_ms, self._advance_slide)

    def _advance_slide(self) -> None:
        self._play_after_id = None
        if not self._is_active or not self._is_playing or not self._filtered_images:
            self._stop_play()
            return
        next_idx = (self._current_idx + 1) % len(self._filtered_images)
        self._show_index(next_idx)
        self._schedule_next_slide()

    def _open_current_external(self) -> None:
        if 0 <= self._current_idx < len(self._filtered_images):
            p = self._filtered_images[self._current_idx]
            try:
                if os.name == "nt":
                    os.startfile(str(p))  # type: ignore[attr-defined]
                else:
                    open_folder_in_explorer(p.parent)
            except Exception:
                pass
