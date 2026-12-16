"""Instant Line Breakdown popup for explaining, re-translating, and editing a cue."""

from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from player.subtitle_overlay import pick_persian_font
from translator_core.engine import TranslationEngine
from translator_core.models import LineExplanation, Register, TranslationResult
from translator_core.subtitles import SubtitleCue


DIALOG_STYLESHEET = """
QDialog {
    background-color: #11141A;
    color: #E5E9F0;
}
QLabel#sectionTitle {
    color: #8892A0;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.8px;
}
QFrame#card {
    background-color: #181C24;
    border: 1px solid #262C38;
    border-radius: 10px;
}
QTextEdit, QListWidget, QComboBox {
    background-color: #12151C;
    color: #F3F4F6;
    border: 1px solid #2A3140;
    border-radius: 8px;
    padding: 8px;
}
QTextEdit:focus, QComboBox:focus {
    border: 1px solid #4F8CFF;
}
QPushButton {
    background-color: #202632;
    color: #E5E9F0;
    border: 1px solid #2F3747;
    border-radius: 7px;
    padding: 7px 14px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #2A3242;
}
QPushButton#primaryBtn {
    background-color: #2D6CDF;
    border: 1px solid #3E7EF2;
    color: #FFFFFF;
}
QPushButton#primaryBtn:hover {
    background-color: #3A7AF0;
}
"""


def format_idiom_entry(item: dict[str, str]) -> str:
    """Format an idioms_and_slang dict into a single readable display string."""
    if not isinstance(item, dict):
        return str(item)
    phrase = (
        item.get("phrase")
        or item.get("idiom")
        or item.get("term")
        or item.get("expression")
        or ""
    ).strip()
    meaning = (
        item.get("meaning")
        or item.get("explanation")
        or item.get("persian")
        or item.get("translation")
        or ""
    ).strip()
    if phrase and meaning:
        return f"{phrase}  —  {meaning}"
    if phrase or meaning:
        return phrase or meaning
    return " / ".join(f"{k}: {v}" for k, v in item.items() if v)


class LineDialog(QDialog):
    """Modal/non-blocking breakdown popup for inspecting, re-translating, and editing a line."""

    explain_requested = Signal(object, list)  # cue, context_before
    retranslate_requested = Signal(object, str, str)  # cue, model_name, register_value
    translation_saved = Signal(int, str)  # cue.index, edited_translation

    def __init__(
        self,
        cue: SubtitleCue,
        engine: TranslationEngine,
        project_id: str = "default",
        context_before: Optional[list[str]] = None,
        available_models: Optional[list[str]] = None,
        parent: Optional[QWidget] = None,
        on_explain: Optional[Callable[[SubtitleCue, list[str]], None]] = None,
        on_retranslate: Optional[Callable[[SubtitleCue, str, str], None]] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Line Breakdown & Edit")
        self.setMinimumWidth(620)
        self.setMaximumWidth(760)
        self.setStyleSheet(DIALOG_STYLESHEET)

        self._cue = cue
        self._engine = engine
        self._project_id = project_id
        self._context_before = list(context_before or [])
        self._original_translation = (cue.translated_text or "").strip()
        self._on_explain = on_explain
        self._on_retranslate = on_retranslate

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        # Source card
        source_card = QFrame(self)
        source_card.setObjectName("card")
        src_layout = QVBoxLayout(source_card)
        src_layout.setContentsMargins(14, 12, 14, 12)
        src_layout.setSpacing(4)
        src_hdr = QLabel(f"ORIGINAL LINE  •  CUE #{cue.index}", source_card)
        src_hdr.setObjectName("sectionTitle")
        self._source_label = QLabel(cue.text.strip(), source_card)
        self._source_label.setWordWrap(True)
        self._source_label.setStyleSheet("font-size: 14px; color: #F8FAFC; font-weight: 500;")
        src_layout.addWidget(src_hdr)
        src_layout.addWidget(self._source_label)
        root.addWidget(source_card)

        # Breakdown card (Natural, Literal, Register Note)
        breakdown_card = QFrame(self)
        breakdown_card.setObjectName("card")
        bd_layout = QVBoxLayout(breakdown_card)
        bd_layout.setContentsMargins(14, 12, 14, 12)
        bd_layout.setSpacing(8)

        nat_hdr = QLabel("NATURAL TRANSLATION", breakdown_card)
        nat_hdr.setObjectName("sectionTitle")
        self._natural_label = QLabel(
            self._original_translation or "Analyzing line…", breakdown_card
        )
        self._natural_label.setWordWrap(True)
        self._natural_label.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self._natural_label.setFont(pick_persian_font(13, bold=True))
        self._natural_label.setStyleSheet("color: #F8FAFC;")

        lit_hdr = QLabel("LITERAL TRANSLATION", breakdown_card)
        lit_hdr.setObjectName("sectionTitle")
        self._literal_label = QLabel("Loading literal gloss…", breakdown_card)
        self._literal_label.setWordWrap(True)
        self._literal_label.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self._literal_label.setFont(pick_persian_font(11))
        self._literal_label.setStyleSheet("color: #B4BDC9;")

        reg_hdr = QLabel("REGISTER & TONE NOTE", breakdown_card)
        reg_hdr.setObjectName("sectionTitle")
        self._register_note_label = QLabel("—", breakdown_card)
        self._register_note_label.setWordWrap(True)
        self._register_note_label.setStyleSheet("color: #9AA4B2; font-size: 12px;")

        bd_layout.addWidget(nat_hdr)
        bd_layout.addWidget(self._natural_label)
        bd_layout.addWidget(lit_hdr)
        bd_layout.addWidget(self._literal_label)
        bd_layout.addWidget(reg_hdr)
        bd_layout.addWidget(self._register_note_label)
        root.addWidget(breakdown_card)

        # Idioms & Slang list
        idioms_hdr = QLabel("IDIOMS & SLANG", self)
        idioms_hdr.setObjectName("sectionTitle")
        root.addWidget(idioms_hdr)

        self._idioms_list = QListWidget(self)
        self._idioms_list.setMaximumHeight(110)
        self._idioms_list.addItem("Fetching idioms & slang notes…")
        root.addWidget(self._idioms_list)

        # Re-translate toolbar
        retrans_row = QHBoxLayout()
        retrans_row.setSpacing(8)
        self._model_combo = QComboBox(self)
        models = list(available_models or [])
        default_model = engine.config.primary_model
        if default_model and default_model not in models:
            models.insert(0, default_model)
        if not models:
            models = ["qwen3.5:9b", "aya-expanse:8b", "gemma3:12b"]
        for m in models:
            self._model_combo.addItem(m)

        self._register_combo = QComboBox(self)
        for reg in Register:
            self._register_combo.addItem(reg.value.capitalize(), reg.value)
        idx = self._register_combo.findData(engine.config.register.value)
        if idx >= 0:
            self._register_combo.setCurrentIndex(idx)

        self._retranslate_btn = QPushButton("Re-translate", self)
        self._retranslate_btn.clicked.connect(self._handle_retranslate_clicked)

        retrans_row.addWidget(QLabel("Model:", self))
        retrans_row.addWidget(self._model_combo, 1)
        retrans_row.addWidget(QLabel("Tone:", self))
        retrans_row.addWidget(self._register_combo)
        retrans_row.addWidget(self._retranslate_btn)
        root.addLayout(retrans_row)

        # Inline edit box
        edit_hdr = QLabel("EDIT PERSIAN TRANSLATION (SAVES TO GOLDEN DATASET)", self)
        edit_hdr.setObjectName("sectionTitle")
        root.addWidget(edit_hdr)

        self._edit_box = QTextEdit(self)
        self._edit_box.setMaximumHeight(86)
        self._edit_box.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self._edit_box.setFont(pick_persian_font(13))
        self._edit_box.setPlainText(self._original_translation)
        root.addWidget(self._edit_box)

        # Footer status & buttons
        footer = QHBoxLayout()
        self._status_label = QLabel("", self)
        self._status_label.setStyleSheet("color: #7DD3FC; font-size: 11px;")

        self._close_btn = QPushButton("Close", self)
        self._close_btn.clicked.connect(self.reject)

        self._save_btn = QPushButton("Save Edit", self)
        self._save_btn.setObjectName("primaryBtn")
        self._save_btn.clicked.connect(self.save_edit)

        footer.addWidget(self._status_label, 1)
        footer.addWidget(self._close_btn)
        footer.addWidget(self._save_btn)
        root.addLayout(footer)

    def trigger_initial_explain(self) -> None:
        """Kick off explanation fetch via callback or signal."""
        self._status_label.setText("Requesting breakdown…")
        if self._on_explain is not None:
            self._on_explain(self._cue, self._context_before)
        self.explain_requested.emit(self._cue, self._context_before)

    def apply_explanation(self, explanation: LineExplanation) -> None:
        """Populate UI fields from a LineExplanation object."""
        self._natural_label.setText(explanation.natural_translation or "—")
        self._literal_label.setText(explanation.literal_translation or "—")
        self._register_note_label.setText(explanation.register_note or "—")

        self._idioms_list.clear()
        if explanation.idioms_and_slang:
            for item in explanation.idioms_and_slang:
                self._idioms_list.addItem(QListWidgetItem(format_idiom_entry(item)))
        else:
            self._idioms_list.addItem(QListWidgetItem("No notable idioms or slang detected."))

        if not self._edit_box.toPlainText().strip() and explanation.natural_translation:
            self._edit_box.setPlainText(explanation.natural_translation)
        self._status_label.setText(f"Explained via {explanation.model_used}")

    def apply_retranslation(self, result: TranslationResult) -> None:
        """Apply a fresh TranslationResult to the breakdown and edit box."""
        self._retranslate_btn.setEnabled(True)
        self._natural_label.setText(result.translated_text)
        self._edit_box.setPlainText(result.translated_text)
        self._cue.translated_text = result.translated_text
        self.translation_saved.emit(self._cue.index, result.translated_text)
        self._status_label.setText(
            f"Re-translated via {result.model_used} ({result.detected_register.value})"
        )

    def apply_error(self, message: str) -> None:
        self._retranslate_btn.setEnabled(True)
        self._status_label.setText(f"Error: {message}")

    def _handle_retranslate_clicked(self) -> None:
        model_name = self._model_combo.currentText().strip()
        reg_val = str(self._register_combo.currentData() or Register.AUTO.value)
        self._retranslate_btn.setEnabled(False)
        self._status_label.setText(f"Re-translating with {model_name}…")
        if self._on_retranslate is not None:
            self._on_retranslate(self._cue, model_name, reg_val)
        self.retranslate_requested.emit(self._cue, model_name, reg_val)

    def save_edit(self) -> Optional[int]:
        """Persist user's edited Persian translation via engine.record_user_edit."""
        edited = self._edit_box.toPlainText().strip()
        if not edited:
            self._status_label.setText("Translation cannot be empty.")
            return None

        reg_val = str(self._register_combo.currentData() or Register.AUTO.value)
        try:
            reg_enum = Register(reg_val)
        except ValueError:
            reg_enum = self._engine.config.register

        row_id = self._engine.record_user_edit(
            source_text=self._cue.text,
            edited_translation=edited,
            project_id=self._project_id,
            domain="subtitle",
            register=reg_enum,
            original_translation=self._original_translation,
            context_before=self._context_before,
        )
        self._cue.translated_text = edited
        self._natural_label.setText(edited)
        self.translation_saved.emit(self._cue.index, edited)
        self._status_label.setText(f"Saved edit (#{row_id}) to golden dataset.")
        self.accept()
        return row_id
