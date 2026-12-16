"""Collapsible side drawer with Transcript, Glossary, and Translation Settings tabs."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from player.subtitle_overlay import pick_persian_font
from translator_core.models import GlossaryEntry, ProviderType, Register, TranslationConfig
from translator_core.subtitles import SubtitleCue


DRAWER_STYLESHEET = """
QFrame#sideDrawer {
    background-color: #12151C;
    border-left: 1px solid #222733;
}
QTabWidget::pane {
    border: none;
    background-color: #12151C;
}
QTabBar::tab {
    background-color: #171B24;
    color: #8E98A8;
    padding: 8px 10px;
    border: none;
    border-bottom: 2px solid transparent;
    font-size: 12px;
    font-weight: 500;
}
QTabBar::tab:selected {
    color: #F3F4F6;
    border-bottom: 2px solid #4F8CFF;
}
QListWidget, QTableWidget, QLineEdit, QComboBox {
    background-color: #0E1016;
    color: #E5E9F0;
    border: 1px solid #252B38;
    border-radius: 6px;
    padding: 5px 8px;
}
QPushButton {
    background-color: #1D222D;
    color: #E5E9F0;
    border: 1px solid #2B3344;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
}
QPushButton:hover {
    background-color: #272E3D;
}
QPushButton#accentBtn {
    background-color: #2D6CDF;
    border-color: #3E7EF2;
    color: #FFFFFF;
}
QProgressBar {
    background-color: #0E1016;
    border: 1px solid #252B38;
    border-radius: 5px;
    text-align: center;
    color: #D1D5DB;
    font-size: 11px;
    height: 16px;
}
QProgressBar::chunk {
    background-color: #3B82F6;
    border-radius: 4px;
}
"""


def _format_timestamp(ms: int) -> str:
    total_sec = max(0, ms // 1000)
    hrs = total_sec // 3600
    mins = (total_sec % 3600) // 60
    secs = total_sec % 60
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


class SideDrawer(QFrame):
    """Right-side collapsible drawer for Transcript, Glossary, and Settings."""

    cue_seek_requested = Signal(float)  # seconds
    cue_explain_requested = Signal(int)  # cue.index
    pretranslate_start_requested = Signal()
    pretranslate_pause_requested = Signal()
    pretranslate_resume_requested = Signal()
    pretranslate_cancel_requested = Signal()
    export_srt_requested = Signal(bool)  # bilingual: False=Persian-only, True=Bilingual

    glossary_upsert_requested = Signal(object)  # GlossaryEntry
    glossary_delete_requested = Signal(str)  # source_term

    refresh_models_requested = Signal()
    config_saved = Signal(object)  # TranslationConfig

    def __init__(self, config: TranslationConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("sideDrawer")
        self.setFixedWidth(385)
        self.setStyleSheet(DRAWER_STYLESHEET)

        self._cues: list[SubtitleCue] = []
        self._cue_row_map: dict[int, int] = {}
        self._active_cue_index: Optional[int] = None
        self._project_id: str = "default"
        self._pretranslate_state: str = "idle"
        self._config = config.model_copy()

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        header = QHBoxLayout()
        title = QLabel("TRANSLATION STUDIO", self)
        title.setStyleSheet(
            "color: #9AA4B2; font-size: 11px; font-weight: 600; letter-spacing: 1.2px;"
        )
        header.addWidget(title)
        header.addStretch()
        root.addLayout(header)

        self._tabs = QTabWidget(self)
        self._tabs.addTab(self._build_transcript_tab(), "Transcript")
        self._tabs.addTab(self._build_glossary_tab(), "Glossary")
        self._tabs.addTab(self._build_settings_tab(), "Settings")
        root.addWidget(self._tabs, 1)

        self.load_config_into_ui(self._config)

    def _build_transcript_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(2, 8, 2, 2)
        layout.setSpacing(8)

        # Pre-translate controls
        ctrl_row = QHBoxLayout()
        self._pre_btn = QPushButton("Pre-Translate All", tab)
        self._pre_btn.setObjectName("accentBtn")
        self._pre_btn.clicked.connect(self._on_pre_btn_clicked)

        self._cancel_pre_btn = QPushButton("Cancel", tab)
        self._cancel_pre_btn.setEnabled(False)
        self._cancel_pre_btn.clicked.connect(self.pretranslate_cancel_requested.emit)

        ctrl_row.addWidget(self._pre_btn, 1)
        ctrl_row.addWidget(self._cancel_pre_btn)
        layout.addLayout(ctrl_row)

        self._progress_bar = QProgressBar(tab)
        self._progress_bar.setValue(0)
        self._progress_bar.setFormat("%v / %m cues")
        layout.addWidget(self._progress_bar)

        # Export row
        exp_row = QHBoxLayout()
        self._export_fa_btn = QPushButton("Export .fa.srt", tab)
        self._export_fa_btn.clicked.connect(lambda: self.export_srt_requested.emit(False))
        self._export_bi_btn = QPushButton("Export Bilingual .srt", tab)
        self._export_bi_btn.clicked.connect(lambda: self.export_srt_requested.emit(True))
        exp_row.addWidget(self._export_fa_btn)
        exp_row.addWidget(self._export_bi_btn)
        layout.addLayout(exp_row)

        self._follow_chk = QCheckBox("Auto-follow playback", tab)
        self._follow_chk.setChecked(True)
        self._follow_chk.setStyleSheet("color: #9AA4B2; font-size: 11px;")
        layout.addWidget(self._follow_chk)

        self._transcript_list = QListWidget(tab)
        self._transcript_list.setWordWrap(True)
        self._transcript_list.setSpacing(3)
        self._transcript_list.itemClicked.connect(self._on_transcript_item_clicked)
        self._transcript_list.itemDoubleClicked.connect(self._on_transcript_item_double_clicked)
        layout.addWidget(self._transcript_list, 1)

        hint = QLabel("Click cue to seek • Double-click to inspect/edit", tab)
        hint.setStyleSheet("color: #6B7280; font-size: 11px;")
        layout.addWidget(hint)
        return tab

    def _build_glossary_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(2, 8, 2, 2)
        layout.setSpacing(8)

        self._glossary_proj_lbl = QLabel("Movie Glossary (default)", tab)
        self._glossary_proj_lbl.setStyleSheet("color: #9AA4B2; font-size: 11px;")
        layout.addWidget(self._glossary_proj_lbl)

        self._glossary_table = QTableWidget(0, 3, tab)
        self._glossary_table.setHorizontalHeaderLabels(["Source", "Persian", "Note"])
        self._glossary_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._glossary_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._glossary_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self._glossary_table, 1)

        form = QFormLayout()
        form.setSpacing(6)
        self._g_source = QLineEdit(tab)
        self._g_source.setPlaceholderText("English term or name")
        self._g_target = QLineEdit(tab)
        self._g_target.setPlaceholderText("معادل فارسی")
        self._g_target.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self._g_target.setFont(pick_persian_font(10))
        self._g_note = QLineEdit(tab)
        self._g_note.setPlaceholderText("Optional context note")

        form.addRow("Source:", self._g_source)
        form.addRow("Persian:", self._g_target)
        form.addRow("Note:", self._g_note)
        layout.addLayout(form)

        btns = QHBoxLayout()
        add_btn = QPushButton("Add / Update", tab)
        add_btn.setObjectName("accentBtn")
        add_btn.clicked.connect(self._on_add_glossary)
        del_btn = QPushButton("Delete Selected", tab)
        del_btn.clicked.connect(self._on_delete_glossary)
        btns.addWidget(add_btn, 1)
        btns.addWidget(del_btn)
        layout.addLayout(btns)
        return tab

    def _build_settings_tab(self) -> QWidget:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        container = QWidget(scroll)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(2, 8, 6, 8)
        layout.setSpacing(10)

        form = QFormLayout()
        form.setSpacing(8)

        self._provider_combo = QComboBox(container)
        self._provider_combo.addItem("Ollama (Local)", ProviderType.OLLAMA.value)
        self._provider_combo.addItem("OpenAI-Compatible", ProviderType.OPENAI_COMPAT.value)
        self._provider_combo.addItem("Google Gemini", ProviderType.GEMINI.value)

        self._ollama_url = QLineEdit(container)
        self._primary_model = QComboBox(container)
        self._primary_model.setEditable(True)
        self._draft_model = QComboBox(container)
        self._draft_model.setEditable(True)

        refresh_btn = QPushButton("Refresh Ollama Models", container)
        refresh_btn.clicked.connect(self.refresh_models_requested.emit)

        self._register_combo = QComboBox(container)
        for reg in Register:
            self._register_combo.addItem(reg.value.capitalize(), reg.value)

        self._two_pass_chk = QCheckBox("2-Pass Polish (Draft -> Refine)", container)
        self._uncensored_chk = QCheckBox("Uncensored fallback on refusal", container)

        # Optional Cloud API settings
        self._api_base_url = QLineEdit(container)
        self._api_base_url.setPlaceholderText("https://api.openai.com/v1")
        self._api_key = QLineEdit(container)
        self._api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._api_model = QLineEdit(container)
        self._api_model.setPlaceholderText("gpt-4o-mini")

        self._gemini_key = QLineEdit(container)
        self._gemini_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._gemini_model = QLineEdit(container)

        form.addRow("Provider:", self._provider_combo)
        form.addRow("Ollama URL:", self._ollama_url)
        form.addRow("Primary Model:", self._primary_model)
        form.addRow("Draft Model:", self._draft_model)
        form.addRow("", refresh_btn)
        form.addRow("Register:", self._register_combo)
        form.addRow("", self._two_pass_chk)
        form.addRow("", self._uncensored_chk)
        form.addRow(QLabel("— Cloud API (Optional) —", container))
        form.addRow("OpenAI Base:", self._api_base_url)
        form.addRow("OpenAI Key:", self._api_key)
        form.addRow("OpenAI Model:", self._api_model)
        form.addRow("Gemini Key:", self._gemini_key)
        form.addRow("Gemini Model:", self._gemini_model)

        layout.addLayout(form)

        save_btn = QPushButton("Apply & Save Settings", container)
        save_btn.setObjectName("accentBtn")
        save_btn.clicked.connect(self._on_save_settings)
        layout.addWidget(save_btn)
        layout.addStretch()

        scroll.setWidget(container)
        return scroll

    # ── Public API ─────────────────────────────────────────────────────────

    def set_project_id(self, project_id: str) -> None:
        self._project_id = project_id or "default"
        self._glossary_proj_lbl.setText(f"Movie Glossary ({self._project_id})")

    def set_cues(self, cues: list[SubtitleCue]) -> None:
        self._cues = list(cues)
        self._cue_row_map.clear()
        self._transcript_list.clear()
        for row, cue in enumerate(self._cues):
            self._cue_row_map[cue.index] = row
            item = QListWidgetItem(self._format_cue_row_text(cue))
            item.setData(Qt.ItemDataRole.UserRole, cue.index)
            self._transcript_list.addItem(item)
        total = max(1, len([c for c in self._cues if c.text.strip()]))
        done = sum(1 for c in self._cues if c.text.strip() and (c.translated_text or "").strip())
        self._progress_bar.setMaximum(total)
        self._progress_bar.setValue(done)

    def update_cue_translations(self, updates: dict[int, str]) -> None:
        for idx, text in updates.items():
            row = self._cue_row_map.get(idx)
            if row is not None and 0 <= row < len(self._cues):
                self._cues[row].translated_text = text
                item = self._transcript_list.item(row)
                if item is not None:
                    item.setText(self._format_cue_row_text(self._cues[row]))

    def highlight_cue(self, cue_index: Optional[int]) -> None:
        if cue_index == self._active_cue_index:
            return
        self._active_cue_index = cue_index
        if cue_index is None:
            self._transcript_list.clearSelection()
            return
        row = self._cue_row_map.get(cue_index)
        if row is not None:
            item = self._transcript_list.item(row)
            if item is not None:
                self._transcript_list.setCurrentItem(item)
                if self._follow_chk.isChecked():
                    self._transcript_list.scrollToItem(item)

    def set_pretranslate_progress(self, done: int, total: int) -> None:
        self._progress_bar.setMaximum(max(1, total))
        self._progress_bar.setValue(min(done, max(1, total)))

    def set_pretranslate_state(self, state: str) -> None:
        self._pretranslate_state = state
        if state == "running":
            self._pre_btn.setText("Pause")
            self._cancel_pre_btn.setEnabled(True)
        elif state == "paused":
            self._pre_btn.setText("Resume")
            self._cancel_pre_btn.setEnabled(True)
        elif state == "completed":
            self._pre_btn.setText("Pre-Translate All")
            self._cancel_pre_btn.setEnabled(False)
        else:
            self._pre_btn.setText("Pre-Translate All")
            self._cancel_pre_btn.setEnabled(False)

    def set_glossary_entries(self, entries: list[GlossaryEntry]) -> None:
        self._glossary_table.setRowCount(0)
        for entry in entries:
            row = self._glossary_table.rowCount()
            self._glossary_table.insertRow(row)
            self._glossary_table.setItem(row, 0, QTableWidgetItem(entry.source_term))
            fa_item = QTableWidgetItem(entry.target_term)
            fa_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self._glossary_table.setItem(row, 1, fa_item)
            self._glossary_table.setItem(row, 2, QTableWidgetItem(entry.note))

    def set_ollama_models(self, models: list[str]) -> None:
        cur_primary = self._primary_model.currentText().strip() or self._config.primary_model
        cur_draft = self._draft_model.currentText().strip() or self._config.draft_model

        combined = list(dict.fromkeys(models + [cur_primary, cur_draft]))
        combined = [m for m in combined if m]

        self._primary_model.clear()
        self._draft_model.clear()
        for m in combined:
            self._primary_model.addItem(m)
            self._draft_model.addItem(m)

        self._primary_model.setCurrentText(cur_primary)
        self._draft_model.setCurrentText(cur_draft)

    def load_config_into_ui(self, config: TranslationConfig) -> None:
        self._config = config.model_copy()
        p_idx = self._provider_combo.findData(config.provider.value)
        if p_idx >= 0:
            self._provider_combo.setCurrentIndex(p_idx)
        self._ollama_url.setText(config.ollama_base_url)
        self.set_ollama_models([config.primary_model, config.draft_model, config.fast_model])
        self._primary_model.setCurrentText(config.primary_model)
        self._draft_model.setCurrentText(config.draft_model)

        r_idx = self._register_combo.findData(config.register.value)
        if r_idx >= 0:
            self._register_combo.setCurrentIndex(r_idx)
        self._two_pass_chk.setChecked(config.two_pass)
        self._uncensored_chk.setChecked(config.enable_uncensored_fallback)
        self._api_base_url.setText(config.api_base_url)
        self._api_key.setText(config.api_key)
        self._api_model.setText(config.api_model)
        self._gemini_key.setText(config.gemini_api_key)
        self._gemini_model.setText(config.gemini_model)

    # ── Internal Slots ─────────────────────────────────────────────────────

    @staticmethod
    def _format_cue_row_text(cue: SubtitleCue) -> str:
        ts = _format_timestamp(cue.start_ms)
        en = cue.text.replace("\n", " ").strip()
        fa = (cue.translated_text or "").replace("\n", " ").strip()
        if fa:
            return f"[{ts}] {en}\n        {fa}"
        return f"[{ts}] {en}"

    def _on_pre_btn_clicked(self) -> None:
        if self._pretranslate_state == "running":
            self.pretranslate_pause_requested.emit()
        elif self._pretranslate_state == "paused":
            self.pretranslate_resume_requested.emit()
        else:
            self.pretranslate_start_requested.emit()

    def _on_transcript_item_clicked(self, item: QListWidgetItem) -> None:
        cue_index = item.data(Qt.ItemDataRole.UserRole)
        for cue in self._cues:
            if cue.index == cue_index:
                self.cue_seek_requested.emit(cue.start_ms / 1000.0)
                break

    def _on_transcript_item_double_clicked(self, item: QListWidgetItem) -> None:
        cue_index = item.data(Qt.ItemDataRole.UserRole)
        if cue_index is not None:
            self.cue_explain_requested.emit(int(cue_index))

    def _on_add_glossary(self) -> None:
        src = self._g_source.text().strip()
        tgt = self._g_target.text().strip()
        note = self._g_note.text().strip()
        if not src or not tgt:
            return
        entry = GlossaryEntry(
            source_term=src,
            target_term=tgt,
            note=note,
            project_id=self._project_id,
        )
        self.glossary_upsert_requested.emit(entry)
        self._g_source.clear()
        self._g_target.clear()
        self._g_note.clear()

    def _on_delete_glossary(self) -> None:
        row = self._glossary_table.currentRow()
        if row < 0:
            return
        item = self._glossary_table.item(row, 0)
        if item and item.text().strip():
            self.glossary_delete_requested.emit(item.text().strip())

    def _on_save_settings(self) -> None:
        provider_val = str(self._provider_combo.currentData() or ProviderType.OLLAMA.value)
        reg_val = str(self._register_combo.currentData() or Register.AUTO.value)
        updated = self._config.model_copy(
            update={
                "provider": ProviderType(provider_val),
                "ollama_base_url": self._ollama_url.text().strip() or "http://127.0.0.1:11434",
                "primary_model": self._primary_model.currentText().strip() or self._config.primary_model,
                "draft_model": self._draft_model.currentText().strip() or self._config.draft_model,
                "register": Register(reg_val),
                "two_pass": self._two_pass_chk.isChecked(),
                "enable_uncensored_fallback": self._uncensored_chk.isChecked(),
                "api_base_url": self._api_base_url.text().strip(),
                "api_key": self._api_key.text().strip(),
                "api_model": self._api_model.text().strip(),
                "gemini_api_key": self._gemini_key.text().strip(),
                "gemini_model": self._gemini_model.text().strip() or "gemini-2.5-pro",
            }
        )
        self._config = updated
        self.config_saved.emit(updated)
