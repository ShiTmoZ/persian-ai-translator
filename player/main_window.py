"""Main minimalist MPV-inspired window with floating OSC, hover header, and side drawer."""

from __future__ import annotations

import logging
import re
import tempfile
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QKeyEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSlider,
    QStyle,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from player.line_dialog import LineDialog
from player.mpv_widget import MpvWidget
from player.side_drawer import SideDrawer
from player.subtitle_overlay import SubtitleDisplayMode, SubtitleOverlay
from player.translator_worker import (
    TranslatorWorker,
    build_context_before,
    export_subtitles_srt,
    find_cue_at_timestamp,
)
from translator_core.config_store import load_config, save_config
from translator_core.engine import TranslationEngine
from translator_core.models import (
    GlossaryEntry,
    LineExplanation,
    Register,
    TranslationConfig,
    TranslationResult,
)
from translator_core.subtitles import SubtitleCue, load_subtitle_file

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".ts", ".flv"}
SUBTITLE_EXTENSIONS = {".srt", ".ass", ".ssa", ".vtt"}


def _format_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hrs = total // 3600
    mins = (total % 3600) // 60
    secs = total % 60
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _derive_project_id(path: str) -> str:
    stem = Path(path).stem.lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return cleaned[:48] or "default"


class _SeekSlider(QSlider):
    """QSlider supporting direct click-to-seek along the timeline."""

    seek_clicked = Signal(int)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.maximum() > self.minimum():
            ratio = max(0.0, min(1.0, event.position().x() / max(1, self.width())))
            val = int(round(self.minimum() + ratio * (self.maximum() - self.minimum())))
            self.setValue(val)
            self.seek_clicked.emit(val)
            event.accept()
            return
        super().mousePressEvent(event)


class MainWindow(QMainWindow):
    """Formal, sleek dark movie player window inspired by MPV."""

    def __init__(
        self,
        config_path: str = "data/config.json",
        force_mock_mpv: bool = False,
        engine: Optional[TranslationEngine] = None,
    ) -> None:
        super().__init__()
        self._config_path = config_path
        self._config: TranslationConfig = load_config(config_path)
        self._engine: TranslationEngine = engine or TranslationEngine(self._config)
        self._worker = TranslatorWorker(self._engine)

        self._cues: list[SubtitleCue] = []
        self._current_video_path: Optional[str] = None
        self._current_sub_path: Optional[str] = None
        self._project_id: str = "default"
        self._embedded_tracks: list[dict] = []
        self._available_models: list[str] = []
        self._active_dialog: Optional[LineDialog] = None
        self._active_dialog_cue_index: Optional[int] = None
        self._seeking_slider: bool = False
        self._osc_visible: bool = True

        self.setWindowTitle("SedaCinema  —  AI Persian Movie Player")
        self.resize(1240, 740)
        self.setMinimumSize(840, 500)
        self.setAcceptDrops(True)
        self.setStyleSheet("QMainWindow { background-color: #0D0F12; }")

        self._build_ui(force_mock_mpv=force_mock_mpv)
        self._connect_signals()
        self._setup_shortcuts()

        # Auto-hide timer for header & floating OSC
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.setInterval(2800)
        self._hide_timer.timeout.connect(self._auto_hide_chrome)

        # Fetch Ollama models in background on startup
        self._worker.request_models()
        self._refresh_glossary()

    def _build_ui(self, force_mock_mpv: bool) -> None:
        central = QWidget(self)
        central.setStyleSheet("background-color: #0D0F12;")
        self.setCentralWidget(central)

        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Left/main stage container holding video + floating overlays
        self._stage = QWidget(central)
        self._stage.setMouseTracking(True)
        self._stage.setStyleSheet("background-color: #0D0F12;")
        root_layout.addWidget(self._stage, 1)

        self._mpv_widget = MpvWidget(self._stage, force_mock=force_mock_mpv)
        self._mpv_widget.setMouseTracking(True)
        self._stage.installEventFilter(self)
        self._mpv_widget.installEventFilter(self)

        # Floating subtitle overlay
        self._subtitle_overlay = SubtitleOverlay(self._stage)

        # Thin hover header bar
        self._header_bar = QFrame(self._stage)
        self._header_bar.setObjectName("hoverHeader")
        self._header_bar.setStyleSheet(
            """
            QFrame#hoverHeader {
                background-color: rgba(20, 23, 30, 210);
                border: 1px solid rgba(255, 255, 255, 20);
                border-radius: 10px;
            }
            QPushButton {
                background-color: rgba(255, 255, 255, 10);
                color: #D5DCE6;
                border: 1px solid rgba(255, 255, 255, 16);
                border-radius: 6px;
                padding: 4px 10px;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 24);
                color: #FFFFFF;
            }
            """
        )
        hdr_layout = QHBoxLayout(self._header_bar)
        hdr_layout.setContentsMargins(12, 6, 12, 6)
        hdr_layout.setSpacing(8)

        self._media_title_lbl = QLabel("No media loaded", self._header_bar)
        self._media_title_lbl.setStyleSheet(
            "color: #E5E9F0; font-size: 12px; font-weight: 500; background: transparent;"
        )

        self._status_pill = QLabel("Ready", self._header_bar)
        self._status_pill.setStyleSheet(
            "color: #7DD3FC; font-size: 11px; background: transparent; padding-left: 8px;"
        )

        self._open_video_btn = QPushButton("Open Video", self._header_bar)
        self._open_video_btn.clicked.connect(self.open_video_dialog)

        self._open_sub_btn = QPushButton("Open Subtitle", self._header_bar)
        self._open_sub_btn.clicked.connect(self.open_subtitle_dialog)

        self._tracks_btn = QPushButton("MKV Tracks", self._header_bar)
        self._tracks_btn.setVisible(False)
        self._tracks_btn.clicked.connect(self._show_embedded_tracks_menu)

        hdr_layout.addWidget(self._media_title_lbl)
        hdr_layout.addWidget(self._status_pill, 1)
        hdr_layout.addWidget(self._tracks_btn)
        hdr_layout.addWidget(self._open_video_btn)
        hdr_layout.addWidget(self._open_sub_btn)

        # Floating OSC bottom bar (#1A1D24)
        self._osc_bar = QFrame(self._stage)
        self._osc_bar.setObjectName("oscBar")
        self._osc_bar.setStyleSheet(
            """
            QFrame#oscBar {
                background-color: rgba(26, 29, 36, 232);
                border: 1px solid rgba(255, 255, 255, 24);
                border-radius: 14px;
            }
            QPushButton {
                background-color: transparent;
                color: #E5E9F0;
                border: 1px solid transparent;
                border-radius: 7px;
                padding: 4px 8px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 18);
                border-color: rgba(255, 255, 255, 22);
            }
            QSlider::groove:horizontal {
                height: 4px;
                background: #2C3240;
                border-radius: 2px;
            }
            QSlider::sub-page:horizontal {
                background: #3B82F6;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #F8FAFC;
                width: 12px;
                height: 12px;
                margin: -4px 0;
                border-radius: 6px;
            }
            """
        )
        osc_layout = QVBoxLayout(self._osc_bar)
        osc_layout.setContentsMargins(16, 10, 16, 10)
        osc_layout.setSpacing(6)

        self._seek_slider = _SeekSlider(Qt.Orientation.Horizontal, self._osc_bar)
        self._seek_slider.setRange(0, 1000)
        self._seek_slider.setValue(0)
        osc_layout.addWidget(self._seek_slider)

        controls = QHBoxLayout()
        controls.setSpacing(6)

        self._play_btn = QPushButton(self._osc_bar)
        self._play_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        self._play_btn.setToolTip("Play / Pause (Space)")
        self._play_btn.clicked.connect(self._mpv_widget.toggle_pause)

        self._time_lbl = QLabel("00:00 / 00:00", self._osc_bar)
        self._time_lbl.setStyleSheet(
            "color: #C7D0DC; font-size: 11px; font-family: Consolas, monospace; background: transparent;"
        )

        self._vol_lbl = QLabel("Vol 85%", self._osc_bar)
        self._vol_lbl.setStyleSheet("color: #9AA4B2; font-size: 11px; background: transparent;")
        self._vol_slider = QSlider(Qt.Orientation.Horizontal, self._osc_bar)
        self._vol_slider.setRange(0, 100)
        self._vol_slider.setValue(self._mpv_widget.volume)
        self._vol_slider.setFixedWidth(72)
        self._vol_slider.valueChanged.connect(self._mpv_widget.set_volume)

        self._sub_mode_btn = QPushButton("Sub: Dual", self._osc_bar)
        self._sub_mode_btn.setToolTip("Cycle Dual / FA / EN / Off (V)")
        self._sub_mode_btn.clicked.connect(self.cycle_subtitle_mode)

        self._explain_btn = QPushButton("Explain (T)", self._osc_bar)
        self._explain_btn.setToolTip("Pause & Explain/Edit current subtitle line (T)")
        self._explain_btn.clicked.connect(self.open_current_line_dialog)

        self._drawer_btn = QPushButton("Drawer (G)", self._osc_bar)
        self._drawer_btn.setToolTip("Toggle Transcript / Glossary / Settings drawer (G)")
        self._drawer_btn.clicked.connect(self.toggle_side_drawer)

        self._fs_btn = QPushButton("Full (F)", self._osc_bar)
        self._fs_btn.setToolTip("Toggle Fullscreen (F)")
        self._fs_btn.clicked.connect(self.toggle_fullscreen)

        controls.addWidget(self._play_btn)
        controls.addWidget(self._time_lbl)
        controls.addStretch()
        controls.addWidget(self._vol_lbl)
        controls.addWidget(self._vol_slider)
        controls.addWidget(self._sub_mode_btn)
        controls.addWidget(self._explain_btn)
        controls.addWidget(self._drawer_btn)
        controls.addWidget(self._fs_btn)
        osc_layout.addLayout(controls)

        # Collapsible right-hand SideDrawer (hidden by default for pure minimalist MPV feel)
        self._side_drawer = SideDrawer(self._config, central)
        self._side_drawer.hide()
        root_layout.addWidget(self._side_drawer)

        self._layout_stage_children()

    def _connect_signals(self) -> None:
        # MpvWidget -> MainWindow
        self._mpv_widget.position_changed.connect(self._on_position_changed)
        self._mpv_widget.duration_changed.connect(self._on_duration_changed)
        self._mpv_widget.playback_state_changed.connect(self._on_playback_state_changed)
        self._mpv_widget.volume_changed.connect(self._on_volume_changed)
        self._mpv_widget.error_occurred.connect(self._set_status_message)

        # Seek slider
        self._seek_slider.sliderPressed.connect(lambda: setattr(self, "_seeking_slider", True))
        self._seek_slider.sliderReleased.connect(self._on_seek_slider_released)
        self._seek_slider.seek_clicked.connect(self._on_seek_slider_value)

        # Subtitle overlay click -> pause & open LineDialog
        self._subtitle_overlay.cue_clicked.connect(self._open_line_dialog_for_cue)

        # Worker -> UI
        self._worker.cues_translated.connect(self._on_cues_translated)
        self._worker.pretranslate_progress.connect(self._side_drawer.set_pretranslate_progress)
        self._worker.pretranslate_state_changed.connect(self._side_drawer.set_pretranslate_state)
        self._worker.line_explained.connect(self._on_line_explained)
        self._worker.line_retranslated.connect(self._on_line_retranslated)
        self._worker.models_listed.connect(self._on_models_listed)
        self._worker.embedded_tracks_probed.connect(self._on_embedded_tracks_probed)
        self._worker.embedded_track_extracted.connect(self._on_embedded_track_extracted)
        self._worker.worker_error.connect(self._on_worker_error)

        # SideDrawer -> Actions
        self._side_drawer.cue_seek_requested.connect(self._seek_to_seconds)
        self._side_drawer.cue_explain_requested.connect(self._open_line_dialog_by_index)
        self._side_drawer.pretranslate_start_requested.connect(self._worker.start_pretranslate)
        self._side_drawer.pretranslate_pause_requested.connect(self._worker.pause_pretranslate)
        self._side_drawer.pretranslate_resume_requested.connect(self._worker.resume_pretranslate)
        self._side_drawer.pretranslate_cancel_requested.connect(self._worker.cancel_pretranslate)
        self._side_drawer.export_srt_requested.connect(self._export_srt_dialog)
        self._side_drawer.glossary_upsert_requested.connect(self._on_glossary_upsert)
        self._side_drawer.glossary_delete_requested.connect(self._on_glossary_delete)
        self._side_drawer.refresh_models_requested.connect(self._worker.request_models)
        self._side_drawer.config_saved.connect(self._on_config_saved)

    def _setup_shortcuts(self) -> None:
        open_vid_sc = QShortcut(QKeySequence("Ctrl+O"), self)
        open_vid_sc.activated.connect(self.open_video_dialog)
        open_sub_sc = QShortcut(QKeySequence("Ctrl+Shift+O"), self)
        open_sub_sc.activated.connect(self.open_subtitle_dialog)

    # ── Layout & Chrome Auto-Hide ──────────────────────────────────────────

    def _layout_stage_children(self) -> None:
        w = self._stage.width()
        h = self._stage.height()
        if w <= 0 or h <= 0:
            return

        self._mpv_widget.setGeometry(0, 0, w, h)

        hdr_w = min(w - 32, 960)
        hdr_h = 42
        self._header_bar.setGeometry((w - hdr_w) // 2, 14, hdr_w, hdr_h)

        osc_w = min(w - 32, 860)
        osc_h = 74
        osc_y = max(64, h - osc_h - 16)
        self._osc_bar.setGeometry((w - osc_w) // 2, osc_y, osc_w, osc_h)

        sub_bottom_margin = (osc_h + 28) if self._osc_visible else 34
        sub_h = max(120, h - sub_bottom_margin - 64)
        self._subtitle_overlay.setGeometry(0, 64, w, sub_h)
        self._subtitle_overlay.raise_()
        self._header_bar.raise_()
        self._osc_bar.raise_()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._layout_stage_children()

    def eventFilter(self, watched, event) -> bool:
        mpv_w = getattr(self, "_mpv_widget", None)
        if watched is self._stage or (mpv_w is not None and watched is mpv_w):
            if event.type() in (QEvent.Type.MouseMove, QEvent.Type.Enter):
                self._show_chrome()
                if mpv_w is not None and not mpv_w.is_paused:
                    self._hide_timer.start()
            elif event.type() == QEvent.Type.Resize:
                self._layout_stage_children()
        return super().eventFilter(watched, event)

    def _show_chrome(self) -> None:
        if not self._osc_visible:
            self._osc_visible = True
            self._header_bar.show()
            self._osc_bar.show()
            self._layout_stage_children()

    def _auto_hide_chrome(self) -> None:
        if self._mpv_widget.is_paused:
            return
        if self._header_bar.underMouse() or self._osc_bar.underMouse():
            self._hide_timer.start()
            return
        self._osc_visible = False
        self._header_bar.hide()
        self._osc_bar.hide()
        self._layout_stage_children()

    # ── Keyboard & Drag-and-Drop ───────────────────────────────────────────

    def keyPressEvent(self, event: QKeyEvent) -> None:
        focus_w = QApplication.focusWidget()
        if isinstance(focus_w, (QLineEdit, QTextEdit)):
            super().keyPressEvent(event)
            return

        key = event.key()
        if key == Qt.Key.Key_Space:
            self._mpv_widget.toggle_pause()
            self._show_chrome()
            event.accept()
            return
        if key == Qt.Key.Key_Left:
            self._seek_relative(-5.0)
            event.accept()
            return
        if key == Qt.Key.Key_Right:
            self._seek_relative(5.0)
            event.accept()
            return
        if key == Qt.Key.Key_Up:
            self._mpv_widget.adjust_volume(5)
            event.accept()
            return
        if key == Qt.Key.Key_Down:
            self._mpv_widget.adjust_volume(-5)
            event.accept()
            return
        if key == Qt.Key.Key_F:
            self.toggle_fullscreen()
            event.accept()
            return
        if key == Qt.Key.Key_Escape and self.isFullScreen():
            self.showNormal()
            event.accept()
            return
        if key == Qt.Key.Key_V:
            self.cycle_subtitle_mode()
            event.accept()
            return
        if key == Qt.Key.Key_T:
            self.open_current_line_dialog()
            event.accept()
            return
        if key == Qt.Key.Key_G:
            self.toggle_side_drawer()
            event.accept()
            return

        super().keyPressEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    suffix = Path(url.toLocalFile()).suffix.lower()
                    if suffix in VIDEO_EXTENSIONS or suffix in SUBTITLE_EXTENSIONS:
                        event.acceptProposedAction()
                        return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            if not url.isLocalFile():
                continue
            file_path = url.toLocalFile()
            suffix = Path(file_path).suffix.lower()
            if suffix in VIDEO_EXTENSIONS:
                self.load_video(file_path)
            elif suffix in SUBTITLE_EXTENSIONS:
                self.load_subtitle(file_path)

    # ── Media & Subtitle Loading ───────────────────────────────────────────

    def open_video_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Video File",
            "",
            "Video Files (*.mp4 *.mkv *.avi *.mov *.webm *.m4v *.ts);;All Files (*)",
        )
        if path:
            self.load_video(path)

    def open_subtitle_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Subtitle File",
            "",
            "Subtitle Files (*.srt *.ass *.ssa *.vtt);;All Files (*)",
        )
        if path:
            self.load_subtitle(path)

    def load_video(self, path: str) -> None:
        self._current_video_path = path
        self._project_id = _derive_project_id(path)
        self._media_title_lbl.setText(Path(path).name)
        self._side_drawer.set_project_id(self._project_id)
        self._refresh_glossary()
        self._mpv_widget.load_file(path)

        # Auto-load matching sidecar subtitle if present
        p = Path(path)
        loaded_sidecar = False
        for ext in (".srt", ".ass", ".vtt"):
            candidate = p.with_suffix(ext)
            if candidate.is_file():
                self.load_subtitle(str(candidate))
                loaded_sidecar = True
                break

        self._embedded_tracks = []
        self._tracks_btn.setVisible(False)
        self._worker.request_probe_embedded(path)
        if not loaded_sidecar:
            self._set_status_message("Loaded video (probing embedded tracks…)")

    def load_subtitle(self, path: str) -> None:
        try:
            cues = load_subtitle_file(path)
        except Exception as exc:
            self._set_status_message(f"Subtitle error: {exc}")
            return

        self._current_sub_path = path
        if not self._current_video_path:
            self._project_id = _derive_project_id(path)
            self._media_title_lbl.setText(Path(path).name)
            self._side_drawer.set_project_id(self._project_id)
            self._refresh_glossary()

        self.set_subtitle_cues(cues)
        self._set_status_message(f"Loaded {len(cues)} cues ({Path(path).name})")

    def set_subtitle_cues(self, cues: list[SubtitleCue]) -> None:
        """Load SubtitleCue list into overlay, side drawer, and live lookahead worker."""
        self._cues = list(cues)
        if self._cues:
            max_sec = max(c.end_ms for c in self._cues) / 1000.0
            self._mpv_widget.set_mock_duration_hint(max_sec + 2.0)
        self._side_drawer.set_cues(self._cues)
        pos_ms = int(round(self._mpv_widget.position_seconds * 1000.0))
        self._worker.set_subtitles(self._cues, self._project_id, initial_position_ms=pos_ms)
        self._sync_cue_to_position(self._mpv_widget.position_seconds)

    # ── Playback & UI Controls ─────────────────────────────────────────────

    def cycle_subtitle_mode(self) -> SubtitleDisplayMode:
        new_mode = self._subtitle_overlay.cycle_mode()
        self._sub_mode_btn.setText(f"Sub: {new_mode.value}")
        self._set_status_message(f"Subtitle mode: {new_mode.value}")
        return new_mode

    def toggle_side_drawer(self) -> None:
        visible = not self._side_drawer.isVisible()
        self._side_drawer.setVisible(visible)
        QTimer.singleShot(0, self._layout_stage_children)

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _seek_relative(self, delta_seconds: float) -> None:
        target = max(0.0, self._mpv_widget.position_seconds + delta_seconds)
        self._seek_to_seconds(target)

    def _seek_to_seconds(self, seconds: float) -> None:
        self._mpv_widget.seek_absolute(seconds)
        pos_ms = int(round(seconds * 1000.0))
        self._worker.notify_position(pos_ms, is_seek=True)
        self._sync_cue_to_position(seconds)

    def _on_seek_slider_released(self) -> None:
        self._seeking_slider = False
        self._on_seek_slider_value(self._seek_slider.value())

    def _on_seek_slider_value(self, slider_val: int) -> None:
        dur = self._mpv_widget.duration_seconds
        if dur > 0:
            target = (slider_val / 1000.0) * dur
            self._seek_to_seconds(target)

    def _on_position_changed(self, seconds: float) -> None:
        dur = self._mpv_widget.duration_seconds
        self._time_lbl.setText(f"{_format_mmss(seconds)} / {_format_mmss(dur)}")
        if not self._seeking_slider and dur > 0:
            val = int(round((seconds / dur) * 1000.0))
            self._seek_slider.blockSignals(True)
            self._seek_slider.setValue(max(0, min(1000, val)))
            self._seek_slider.blockSignals(False)

        self._worker.notify_position(int(round(seconds * 1000.0)), is_seek=False)
        self._sync_cue_to_position(seconds)

    def _on_duration_changed(self, seconds: float) -> None:
        pos = self._mpv_widget.position_seconds
        self._time_lbl.setText(f"{_format_mmss(pos)} / {_format_mmss(seconds)}")

    def _on_playback_state_changed(self, playing: bool) -> None:
        icon = (
            QStyle.StandardPixmap.SP_MediaPause
            if playing
            else QStyle.StandardPixmap.SP_MediaPlay
        )
        self._play_btn.setIcon(self.style().standardIcon(icon))
        if playing:
            self._hide_timer.start()
        else:
            self._hide_timer.stop()
            self._show_chrome()

    def _on_volume_changed(self, volume: int) -> None:
        self._vol_lbl.setText(f"Vol {volume}%")
        self._vol_slider.blockSignals(True)
        self._vol_slider.setValue(volume)
        self._vol_slider.blockSignals(False)

    def _sync_cue_to_position(self, seconds: float) -> None:
        pos_ms = int(round(seconds * 1000.0))
        cue = find_cue_at_timestamp(self._cues, pos_ms)
        self._subtitle_overlay.set_cue(cue)
        self._side_drawer.highlight_cue(cue.index if cue else None)

    # ── Line Breakdown & Worker Callbacks ──────────────────────────────────

    def open_current_line_dialog(self) -> None:
        cue = self._subtitle_overlay.current_cue
        if cue is None and self._cues:
            pos_ms = int(round(self._mpv_widget.position_seconds * 1000.0))
            cue = find_cue_at_timestamp(self._cues, pos_ms) or self._cues[0]
        if cue is not None:
            self._open_line_dialog_for_cue(cue)
        else:
            self._set_status_message("No active subtitle cue to inspect.")

    def _open_line_dialog_by_index(self, cue_index: int) -> None:
        for cue in self._cues:
            if cue.index == cue_index:
                self._open_line_dialog_for_cue(cue)
                break

    def _open_line_dialog_for_cue(self, cue: SubtitleCue) -> None:
        self._mpv_widget.pause()
        ctx = build_context_before(self._cues, cue.index, window=4)
        dialog = LineDialog(
            cue=cue,
            engine=self._engine,
            project_id=self._project_id,
            context_before=ctx,
            available_models=self._available_models,
            parent=self,
        )
        dialog.explain_requested.connect(
            lambda c, context: self._worker.request_explain(c, context, self._project_id)
        )
        dialog.retranslate_requested.connect(
            lambda c, model, reg: self._worker.request_retranslate(
                c,
                ctx,
                self._project_id,
                model,
                Register(reg) if reg else None,
            )
        )
        dialog.translation_saved.connect(self._on_line_edit_saved)
        self._active_dialog = dialog
        self._active_dialog_cue_index = cue.index
        dialog.trigger_initial_explain()
        dialog.exec()
        self._active_dialog = None
        self._active_dialog_cue_index = None

    def _on_cues_translated(self, updates: dict) -> None:
        for cue in self._cues:
            if cue.index in updates:
                cue.translated_text = updates[cue.index]
        self._side_drawer.update_cue_translations(updates)
        self._sync_cue_to_position(self._mpv_widget.position_seconds)

    def _on_line_explained(self, cue_index: int, explanation: LineExplanation) -> None:
        if self._active_dialog is not None and self._active_dialog_cue_index == cue_index:
            self._active_dialog.apply_explanation(explanation)

    def _on_line_retranslated(self, cue_index: int, result: TranslationResult) -> None:
        if self._active_dialog is not None and self._active_dialog_cue_index == cue_index:
            self._active_dialog.apply_retranslation(result)

    def _on_line_edit_saved(self, cue_index: int, edited_text: str) -> None:
        self._worker.update_cue_translation(cue_index, edited_text)
        self._on_cues_translated({cue_index: edited_text})
        self._set_status_message(f"Saved edit for cue #{cue_index}")

    def _on_models_listed(self, models: list[str]) -> None:
        self._available_models = list(models)
        self._side_drawer.set_ollama_models(models)

    def _on_embedded_tracks_probed(self, video_path: str, tracks: list) -> None:
        if video_path != self._current_video_path:
            return
        self._embedded_tracks = list(tracks)
        self._tracks_btn.setVisible(bool(tracks))
        if tracks:
            self._set_status_message(f"Found {len(tracks)} embedded subtitle track(s)")

    def _show_embedded_tracks_menu(self) -> None:
        if not self._embedded_tracks or not self._current_video_path:
            return
        menu = QMenu(self)
        for trk in self._embedded_tracks:
            idx = trk.get("track_index", trk.get("index", 0))
            lang = trk.get("language") or "und"
            title = trk.get("title") or trk.get("codec") or "subtitle"
            action = menu.addAction(f"Track #{idx} [{lang}] — {title}")
            action.triggered.connect(lambda _=False, t_idx=idx: self._extract_track(t_idx))
        menu.exec(self._tracks_btn.mapToGlobal(self._tracks_btn.rect().bottomLeft()))

    def _extract_track(self, track_index: int) -> None:
        if not self._current_video_path:
            return
        out_dir = Path(tempfile.gettempdir()) / "translate_player_subs"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{self._project_id}_track_{track_index}.srt"
        self._set_status_message(f"Extracting MKV subtitle track #{track_index}…")
        self._worker.request_extract_embedded(
            self._current_video_path, int(track_index), str(out_path)
        )

    def _on_embedded_track_extracted(self, extracted_path: str) -> None:
        self.load_subtitle(extracted_path)

    def _on_worker_error(self, message: str) -> None:
        self._set_status_message(message)
        if self._active_dialog is not None:
            self._active_dialog.apply_error(message)

    # ── Export, Glossary, Settings ─────────────────────────────────────────

    def _export_srt_dialog(self, bilingual: bool) -> None:
        if not self._cues:
            self._set_status_message("No subtitles loaded to export.")
            return
        default_name = "subtitle.bilingual.fa.srt" if bilingual else "subtitle.fa.srt"
        if self._current_sub_path:
            stem = Path(self._current_sub_path).stem
            suffix = ".bilingual.fa.srt" if bilingual else ".fa.srt"
            default_name = str(Path(self._current_sub_path).with_name(f"{stem}{suffix}"))
        elif self._current_video_path:
            stem = Path(self._current_video_path).stem
            suffix = ".bilingual.fa.srt" if bilingual else ".fa.srt"
            default_name = str(Path(self._current_video_path).with_name(f"{stem}{suffix}"))

        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Translated Subtitles",
            default_name,
            "SubRip Subtitle (*.srt)",
        )
        if not out_path:
            return
        try:
            saved = export_subtitles_srt(self._cues, out_path, bilingual=bilingual)
            self._set_status_message(f"Exported {saved.name}")
        except Exception as exc:
            QMessageBox.warning(self, "Export Failed", str(exc))

    def _refresh_glossary(self) -> None:
        try:
            entries = self._engine.get_glossary(self._project_id)
            self._side_drawer.set_glossary_entries(entries)
        except Exception as exc:
            logger.debug("Glossary load skipped: %s", exc)

    def _on_glossary_upsert(self, entry: GlossaryEntry) -> None:
        self._engine.upsert_glossary_entry(entry)
        self._refresh_glossary()
        self._set_status_message(f"Glossary updated: {entry.source_term}")

    def _on_glossary_delete(self, source_term: str) -> None:
        self._engine.delete_glossary_entry(self._project_id, source_term)
        self._refresh_glossary()
        self._set_status_message(f"Deleted glossary term: {source_term}")

    def _on_config_saved(self, new_config: TranslationConfig) -> None:
        self._config = new_config
        save_config(new_config, self._config_path)
        self._engine.update_config(new_config)
        self._worker.request_models()
        self._set_status_message("Translation settings saved")

    def _set_status_message(self, msg: str) -> None:
        self._status_pill.setText(msg)

    def closeEvent(self, event) -> None:
        self._worker.shutdown()
        self._mpv_widget.shutdown()
        super().closeEvent(event)
