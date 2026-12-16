"""Qt video surface widget backed by libmpv with graceful demo/mock fallback."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from player.setup_mpv import (
    configure_mpv_dll_directory,
    get_mpv_bin_dir,
    manual_setup_instructions,
)

logger = logging.getLogger(__name__)


def _probe_media_duration(video_path: str) -> Optional[float]:
    """Use ffprobe if available to determine media duration in seconds."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                video_path,
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            val = float(proc.stdout.strip())
            if val > 0:
                return val
    except Exception:
        pass
    return None


class MpvWidget(QWidget):
    """Embeds libmpv natively via Qt winId(), falling back cleanly if DLL is missing."""

    position_changed = Signal(float)
    duration_changed = Signal(float)
    playback_state_changed = Signal(bool)  # True = playing, False = paused
    volume_changed = Signal(int)
    media_loaded = Signal(str)
    error_occurred = Signal(str)

    # Internal cross-thread marshaling signals from python-mpv callbacks
    _mpv_pos_signal = Signal(float)
    _mpv_dur_signal = Signal(float)
    _mpv_pause_signal = Signal(bool)
    _mpv_vol_signal = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None, force_mock: bool = False) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setMinimumSize(640, 360)
        self.setStyleSheet("background-color: #0D0F12;")

        self._mpv = None
        self._mock_mode = False
        self._init_error: str = ""
        self._current_file: Optional[str] = None
        self._position: float = 0.0
        self._duration: float = 0.0
        self._paused: bool = True
        self._volume: int = 85

        self._mpv_pos_signal.connect(self._on_mpv_pos)
        self._mpv_dur_signal.connect(self._on_mpv_dur)
        self._mpv_pause_signal.connect(self._on_mpv_pause)
        self._mpv_vol_signal.connect(self._on_mpv_vol)

        # Mock playback timer (active only in fallback/demo mode)
        self._mock_timer = QTimer(self)
        self._mock_timer.setInterval(100)
        self._mock_timer.timeout.connect(self._tick_mock)

        # Fallback UI banner (hidden when libmpv is active)
        self._fallback_container = QWidget(self)
        self._fallback_container.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout = QVBoxLayout(self._fallback_container)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(10)

        self._title_label = QLabel("CINEMA CANVAS  •  DEMO PLAYBACK MODE", self._fallback_container)
        self._title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._title_label.setStyleSheet(
            "color: #E5E9F0; font-size: 14px; font-weight: 600; letter-spacing: 2px;"
            "background: transparent;"
        )

        self._media_label = QLabel("Drop a video or .srt/.ass subtitle file here", self._fallback_container)
        self._media_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._media_label.setStyleSheet(
            "color: #9AA4B2; font-size: 13px; background: transparent;"
        )

        self._hint_label = QLabel("", self._fallback_container)
        self._hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint_label.setWordWrap(True)
        self._hint_label.setMaximumWidth(620)
        self._hint_label.setStyleSheet(
            "color: #6B7280; font-size: 11px; padding: 8px 14px;"
            "background-color: rgba(26, 29, 36, 175);"
            "border: 1px solid rgba(255, 255, 255, 18);"
            "border-radius: 8px;"
        )

        layout.addWidget(self._title_label)
        layout.addWidget(self._media_label)
        layout.addWidget(self._hint_label)

        overlay_layout = QVBoxLayout(self)
        overlay_layout.setContentsMargins(24, 24, 24, 120)
        overlay_layout.addWidget(self._fallback_container, alignment=Qt.AlignmentFlag.AlignCenter)

        self._init_backend(force_mock=force_mock)

    def _init_backend(self, force_mock: bool = False) -> None:
        if force_mock:
            self._enter_mock_mode("Demo playback surface active (mock mode).")
            return

        dll_path = configure_mpv_dll_directory()
        try:
            import mpv  # type: ignore
        except (ImportError, OSError) as exc:
            self._enter_mock_mode(
                f"libmpv unavailable ({exc}).\n{manual_setup_instructions(get_mpv_bin_dir())}"
            )
            return

        if dll_path is None:
            # python-mpv might still find libmpv elsewhere, or raise OSError on MPV()
            logger.debug("libmpv-2.dll not found in player/bin; attempting mpv.MPV() anyway.")

        try:
            wid = str(int(self.winId()))
            player = mpv.MPV(
                wid=wid,
                vo="gpu",
                hwdec="auto-safe",
                keep_open="yes",
                idle="yes",
                osc=False,
                input_default_bindings=False,
                input_vo_keyboard=False,
                sub_visibility=False,
                sub_auto="no",
                volume=self._volume,
            )

            @player.property_observer("time-pos")
            def _on_time_pos(_name, value):
                if value is not None:
                    self._mpv_pos_signal.emit(float(value))

            @player.property_observer("duration")
            def _on_duration(_name, value):
                if value is not None:
                    self._mpv_dur_signal.emit(float(value))

            @player.property_observer("pause")
            def _on_pause(_name, value):
                if value is not None:
                    self._mpv_pause_signal.emit(bool(value))

            @player.property_observer("volume")
            def _on_volume(_name, value):
                if value is not None:
                    self._mpv_vol_signal.emit(int(round(float(value))))

            self._mpv = player
            self._mock_mode = False
            self._fallback_container.hide()
        except Exception as exc:
            self._enter_mock_mode(
                f"libmpv initialization failed ({exc}).\n{manual_setup_instructions(get_mpv_bin_dir())}"
            )

    def _enter_mock_mode(self, reason: str) -> None:
        self._mpv = None
        self._mock_mode = True
        self._init_error = reason
        self._hint_label.setText(reason)
        self._fallback_container.show()
        self.update()

    @property
    def is_mock_mode(self) -> bool:
        return self._mock_mode

    @property
    def init_error(self) -> str:
        return self._init_error

    @property
    def position_seconds(self) -> float:
        return self._position

    @property
    def duration_seconds(self) -> float:
        return self._duration

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def volume(self) -> int:
        return self._volume

    def _on_mpv_pos(self, pos: float) -> None:
        self._position = max(0.0, pos)
        self.position_changed.emit(self._position)

    def _on_mpv_dur(self, dur: float) -> None:
        self._duration = max(0.0, dur)
        self.duration_changed.emit(self._duration)

    def _on_mpv_pause(self, paused: bool) -> None:
        self._paused = paused
        self.playback_state_changed.emit(not paused)

    def _on_mpv_vol(self, vol: int) -> None:
        self._volume = max(0, min(100, vol))
        self.volume_changed.emit(self._volume)

    def _tick_mock(self) -> None:
        if self._paused or self._duration <= 0:
            return
        self._position = min(self._duration, self._position + 0.1)
        self.position_changed.emit(self._position)
        if self._position >= self._duration:
            self._paused = True
            self._mock_timer.stop()
            self.playback_state_changed.emit(False)

    def set_mock_duration_hint(self, seconds: float) -> None:
        """Allow subtitle timelines to drive duration in demo mode when no video duration exists."""
        if self._mock_mode and seconds > self._duration:
            self._duration = seconds
            self.duration_changed.emit(self._duration)

    def load_file(self, path: str) -> None:
        """Load a media file into libmpv or the demo surface."""
        self._current_file = path
        name = Path(path).name
        if self._mock_mode:
            self._position = 0.0
            probed = _probe_media_duration(path)
            self._duration = probed if probed else max(self._duration, 180.0)
            self._paused = False
            self._media_label.setText(f"Loaded (Demo Mode): {name}")
            self._mock_timer.start()
            self.duration_changed.emit(self._duration)
            self.position_changed.emit(0.0)
            self.playback_state_changed.emit(True)
            self.media_loaded.emit(path)
            self.update()
            return

        try:
            self._mpv.play(path)  # type: ignore[union-attr]
            self._mpv.pause = False  # type: ignore[union-attr]
            self._paused = False
            self.playback_state_changed.emit(True)
            self.media_loaded.emit(path)
        except Exception as exc:
            self.error_occurred.emit(f"Failed to load media: {exc}")

    def play(self) -> None:
        if self._mock_mode:
            if self._duration <= 0:
                self._duration = 180.0
                self.duration_changed.emit(self._duration)
            self._paused = False
            self._mock_timer.start()
            self.playback_state_changed.emit(True)
            return
        if self._mpv is not None:
            self._mpv.pause = False

    def pause(self) -> None:
        if self._mock_mode:
            self._paused = True
            self._mock_timer.stop()
            self.playback_state_changed.emit(False)
            return
        if self._mpv is not None:
            self._mpv.pause = True

    def toggle_pause(self) -> None:
        if self._paused:
            self.play()
        else:
            self.pause()

    def seek_relative(self, delta_seconds: float) -> None:
        target = max(0.0, self._position + delta_seconds)
        if self._duration > 0:
            target = min(self._duration, target)
        self.seek_absolute(target)

    def seek_absolute(self, seconds: float) -> None:
        clamped = max(0.0, seconds)
        if self._duration > 0:
            clamped = min(self._duration, clamped)
        if self._mock_mode:
            self._position = clamped
            self.position_changed.emit(self._position)
            return
        if self._mpv is not None:
            try:
                self._mpv.seek(clamped, reference="absolute")
                self._position = clamped
                self.position_changed.emit(clamped)
            except Exception as exc:
                self.error_occurred.emit(f"Seek failed: {exc}")

    def set_volume(self, volume: int) -> None:
        vol = max(0, min(100, int(volume)))
        self._volume = vol
        if self._mock_mode:
            self.volume_changed.emit(vol)
            return
        if self._mpv is not None:
            self._mpv.volume = vol

    def adjust_volume(self, delta: int) -> None:
        self.set_volume(self._volume + delta)

    def shutdown(self) -> None:
        self._mock_timer.stop()
        if self._mpv is not None:
            try:
                self._mpv.terminate()
            except Exception:
                pass
            self._mpv = None

    def paintEvent(self, event) -> None:
        if not self._mock_mode:
            super().paintEvent(event)
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect()

        # Subtle dark cinema gradient canvas (#0D0F12 -> #141820 -> #0D0F12)
        grad = QLinearGradient(0, 0, 0, rect.height())
        grad.setColorAt(0.0, QColor("#0B0D10"))
        grad.setColorAt(0.5, QColor("#131720"))
        grad.setColorAt(1.0, QColor("#0B0D10"))
        painter.fillRect(rect, grad)

        # Minimalist subtle 2.39:1 letterbox frame accent
        frame_margin_x = max(32, int(rect.width() * 0.06))
        frame_margin_y = max(28, int(rect.height() * 0.08))
        frame_rect = rect.adjusted(frame_margin_x, frame_margin_y, -frame_margin_x, -frame_margin_y)
        painter.setPen(QPen(QColor(255, 255, 255, 14), 1))
        painter.drawRoundedRect(frame_rect, 10, 10)
        painter.end()
