"""Clickable bilingual/RTL subtitle overlay widget for the movie player."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QCursor, QFont, QFontDatabase
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from translator_core.subtitles import SubtitleCue

RLM = "\u200F"
RLE = "\u202B"
PDF = "\u202C"


class SubtitleDisplayMode(str, Enum):
    DUAL = "Dual"
    FA = "FA"
    EN = "EN"
    OFF = "Off"

    def next_mode(self) -> "SubtitleDisplayMode":
        order = [
            SubtitleDisplayMode.DUAL,
            SubtitleDisplayMode.FA,
            SubtitleDisplayMode.EN,
            SubtitleDisplayMode.OFF,
        ]
        idx = order.index(self)
        return order[(idx + 1) % len(order)]


def wrap_persian_rtl(text: str) -> str:
    """Wrap Persian text with RTL directional marks so mixed tokens render right-to-left."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    lines = []
    for line in cleaned.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if not stripped.startswith(RLM) and not stripped.startswith(RLE):
            lines.append(f"{RLE}{RLM}{stripped}{PDF}")
        else:
            lines.append(stripped)
    return "\n".join(lines)


def format_subtitle_lines(
    cue: Optional[SubtitleCue],
    mode: SubtitleDisplayMode,
) -> tuple[str, str]:
    """Return (english_text, persian_rtl_text) to render for a cue in the given mode."""
    if cue is None or mode == SubtitleDisplayMode.OFF:
        return ("", "")

    en_text = cue.text.strip()
    fa_raw = (cue.translated_text or "").strip()
    fa_text = wrap_persian_rtl(fa_raw) if fa_raw else ""

    if mode == SubtitleDisplayMode.DUAL:
        return (en_text, fa_text)
    if mode == SubtitleDisplayMode.FA:
        return ("", fa_text)
    if mode == SubtitleDisplayMode.EN:
        return (en_text, "")
    return ("", "")


def pick_persian_font(point_size: int = 16, bold: bool = False) -> QFont:
    """Select Vazirmatn if installed, falling back gracefully to Segoe UI or Tahoma."""
    families = set(QFontDatabase.families())
    chosen = "Tahoma"
    for candidate in ("Vazirmatn", "Vazirmatn UI", "Vazir", "Segoe UI", "Tahoma"):
        if candidate in families:
            chosen = candidate
            break
    font = QFont(chosen, point_size)
    if bold:
        font.setWeight(QFont.Weight.DemiBold)
    return font


class _ClickablePill(QFrame):
    clicked = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)


class SubtitleOverlay(QWidget):
    """Floating bottom subtitle pill supporting Dual/FA/EN/Off modes and click-to-explain."""

    cue_clicked = Signal(object)  # emits SubtitleCue

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setStyleSheet("background: transparent;")
        self._mode: SubtitleDisplayMode = SubtitleDisplayMode.DUAL
        self._current_cue: Optional[SubtitleCue] = None
        self._font_scale: float = 1.0

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 0, 24, 0)
        outer.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom)

        self._pill = _ClickablePill(self)
        self._pill.setObjectName("subtitlePill")
        self._pill.setToolTip("Click subtitle to pause & inspect/edit translation (T)")
        self._pill.clicked.connect(self._on_pill_clicked)
        self._pill.setStyleSheet(
            """
            QFrame#subtitlePill {
                background-color: rgba(13, 15, 18, 208);
                border: 1px solid rgba(255, 255, 255, 26);
                border-radius: 12px;
            }
            QFrame#subtitlePill:hover {
                background-color: rgba(20, 24, 32, 228);
                border: 1px solid rgba(96, 165, 250, 120);
            }
            """
        )

        pill_layout = QVBoxLayout(self._pill)
        pill_layout.setContentsMargins(20, 10, 20, 12)
        pill_layout.setSpacing(5)

        self._en_label = QLabel("", self._pill)
        self._en_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._en_label.setWordWrap(True)
        self._en_label.setMaximumWidth(860)
        self._en_label.setTextFormat(Qt.TextFormat.PlainText)
        self._en_label.setStyleSheet(
            "color: #B4BDC9; background: transparent; border: none;"
        )

        self._fa_label = QLabel("", self._pill)
        self._fa_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._fa_label.setWordWrap(True)
        self._fa_label.setMaximumWidth(860)
        self._fa_label.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self._fa_label.setTextFormat(Qt.TextFormat.PlainText)
        self._fa_label.setStyleSheet(
            "color: #F8FAFC; background: transparent; border: none;"
        )

        pill_layout.addWidget(self._en_label)
        pill_layout.addWidget(self._fa_label)
        outer.addWidget(self._pill)

        self._apply_fonts()
        self._pill.hide()

    def _apply_fonts(self) -> None:
        en_size = max(10, int(round(12 * self._font_scale)))
        fa_size = max(12, int(round(17 * self._font_scale)))
        en_font = QFont("Segoe UI", en_size)
        en_font.setWeight(QFont.Weight.Normal)
        self._en_label.setFont(en_font)
        self._fa_label.setFont(pick_persian_font(fa_size, bold=True))

    @property
    def mode(self) -> SubtitleDisplayMode:
        return self._mode

    @property
    def current_cue(self) -> Optional[SubtitleCue]:
        return self._current_cue

    def set_mode(self, mode: SubtitleDisplayMode) -> None:
        self._mode = mode
        self._refresh()

    def cycle_mode(self) -> SubtitleDisplayMode:
        self._mode = self._mode.next_mode()
        self._refresh()
        return self._mode

    def set_font_scale(self, scale: float) -> None:
        self._font_scale = max(0.75, min(1.6, scale))
        self._apply_fonts()

    def set_cue(self, cue: Optional[SubtitleCue]) -> None:
        self._current_cue = cue
        self._refresh()

    def _refresh(self) -> None:
        en_text, fa_text = format_subtitle_lines(self._current_cue, self._mode)

        if self._mode == SubtitleDisplayMode.OFF or self._current_cue is None:
            self._en_label.clear()
            self._fa_label.clear()
            self._pill.hide()
            return

        if self._mode == SubtitleDisplayMode.DUAL:
            self._en_label.setVisible(bool(en_text))
            self._en_label.setText(en_text)
            if fa_text:
                self._fa_label.setStyleSheet("color: #F8FAFC; background: transparent; border: none;")
                self._fa_label.setText(fa_text)
                self._fa_label.setVisible(True)
            else:
                self._fa_label.setStyleSheet("color: #6B7280; background: transparent; border: none;")
                self._fa_label.setText("… در حال ترجمه")
                self._fa_label.setVisible(True)
        elif self._mode == SubtitleDisplayMode.FA:
            self._en_label.setVisible(False)
            self._en_label.clear()
            self._fa_label.setVisible(True)
            if fa_text:
                self._fa_label.setStyleSheet("color: #F8FAFC; background: transparent; border: none;")
                self._fa_label.setText(fa_text)
            else:
                self._fa_label.setStyleSheet("color: #6B7280; background: transparent; border: none;")
                self._fa_label.setText("… در حال ترجمه")
        elif self._mode == SubtitleDisplayMode.EN:
            self._fa_label.setVisible(False)
            self._fa_label.clear()
            self._en_label.setVisible(bool(en_text))
            self._en_label.setText(en_text)

        if not self._en_label.isHidden() or not self._fa_label.isHidden():
            self._pill.adjustSize()
            self._pill.show()
            self._pill.raise_()
        else:
            self._pill.hide()

    def _on_pill_clicked(self) -> None:
        if self._current_cue is not None:
            self.cue_clicked.emit(self._current_cue)
