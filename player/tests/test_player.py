"""Offscreen PySide6 unit tests for player/."""

from __future__ import annotations

import builtins
import os
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from player.line_dialog import LineDialog
from player.main_window import MainWindow
from player.mpv_widget import MpvWidget
from player.subtitle_overlay import (
    RLM,
    RLE,
    SubtitleDisplayMode,
    SubtitleOverlay,
    format_subtitle_lines,
)
from player.translator_worker import (
    TranslatorWorker,
    export_subtitles_srt,
    find_cue_at_timestamp,
    select_lookahead_cues,
)
from translator_core.engine import TranslationEngine
from translator_core.models import (
    LineExplanation,
    ProviderType,
    Register,
    TranslationConfig,
    TranslationResult,
)
from translator_core.subtitles import SubtitleCue, load_subtitle_file


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    yield app


def _make_sample_cues(count: int = 30) -> list[SubtitleCue]:
    cues = []
    for i in range(1, count + 1):
        start_ms = (i - 1) * 4000 + 500
        end_ms = start_ms + 3000
        cues.append(
            SubtitleCue(
                index=i,
                start_ms=start_ms,
                end_ms=end_ms,
                text=f"Sample movie line number {i}.",
                translated_text="",
            )
        )
    return cues


def _make_temp_engine(tmp_path: Path) -> TranslationEngine:
    cfg = TranslationConfig(
        db_path=str(tmp_path / "test_translate.db"),
        primary_model="qwen3.5:9b",
        register=Register.COLLOQUIAL,
    )
    return TranslationEngine(cfg)


def test_cue_lookup_by_timestamp():
    cues = _make_sample_cues(5)
    assert find_cue_at_timestamp(cues, 0) is None
    cue1 = find_cue_at_timestamp(cues, 500)
    assert cue1 is not None and cue1.index == 1
    cue1_mid = find_cue_at_timestamp(cues, 2000)
    assert cue1_mid is not None and cue1_mid.index == 1
    assert find_cue_at_timestamp(cues, 3800) is None  # gap between cue 1 (3500) and cue 2 (4500)
    cue3 = find_cue_at_timestamp(cues, 9000)
    assert cue3 is not None and cue3.index == 3
    assert find_cue_at_timestamp([], 1000) is None


def test_lookahead_priority_on_seek():
    cues = _make_sample_cues(30)
    # Seek to cue 20 (starts at 19*4000 + 500 = 76500ms)
    selected = select_lookahead_cues(cues, position_ms=77000, window_size=15)
    assert len(selected) == 11  # cues 20..30 inclusive
    assert [c.index for c in selected] == list(range(20, 31))

    # Mark cue 21 as already translated -> should skip it
    cues[20].translated_text = "خط بیست و یک"
    selected2 = select_lookahead_cues(cues, position_ms=77000, window_size=5)
    assert [c.index for c in selected2] == [20, 22, 23, 24, 25]


def test_worker_lookahead_reprioritizes_on_seek(qapp, tmp_path):
    cues = _make_sample_cues(25)
    engine = _make_temp_engine(tmp_path)
    seen_batches: list[list[int]] = []

    async def fake_translate_batch(
        cues, project_id, context_before=None, register=None, model_override=None
    ):
        indices = [idx for idx, _ in cues]
        seen_batches.append(indices)
        return {
            idx: TranslationResult(
                source_text=txt,
                translated_text=f"ترجمه خط {idx}",
                detected_register=Register.COLLOQUIAL,
                model_used="mock-model",
                provider_used=ProviderType.OLLAMA,
            )
            for idx, txt in cues
        }

    engine.translate_subtitle_batch = fake_translate_batch  # type: ignore[method-assign]
    engine.list_ollama_models = MagicMock()

    worker = TranslatorWorker(engine, lookahead_window=15, batch_chunk_size=5)
    try:
        # Start near cue 18 (17*4000 + 500 = 68500ms)
        worker.set_subtitles(cues, "movie_seek_test", initial_position_ms=69000)

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not seen_batches:
            qapp.processEvents()
            time.sleep(0.05)

        assert seen_batches, "Worker did not translate lookahead batch"
        assert seen_batches[0][0] == 18

        # Now seek backwards to cue 5 (4*4000 + 500 = 16500ms) and verify immediate re-prioritization
        seen_batches.clear()
        worker.notify_position(17000, is_seek=True)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not seen_batches:
            qapp.processEvents()
            time.sleep(0.05)

        assert seen_batches, "Worker did not re-prioritize after seek"
        assert any(batch[0] == 5 for batch in seen_batches)
    finally:
        worker.shutdown()


def test_dual_fa_en_off_formatting(qapp):
    cue = SubtitleCue(
        index=1,
        start_ms=1000,
        end_ms=4000,
        text="Don't sweat it, we've got plenty of time.",
        translated_text="سخت نگیر، کلی وقت داریم.",
    )
    en, fa = format_subtitle_lines(cue, SubtitleDisplayMode.DUAL)
    assert en == cue.text
    assert RLM in fa and RLE in fa
    assert "سخت نگیر، کلی وقت داریم." in fa

    en_only_en, en_only_fa = format_subtitle_lines(cue, SubtitleDisplayMode.EN)
    assert en_only_en == cue.text
    assert en_only_fa == ""

    fa_only_en, fa_only_fa = format_subtitle_lines(cue, SubtitleDisplayMode.FA)
    assert fa_only_en == ""
    assert "سخت نگیر، کلی وقت داریم." in fa_only_fa

    off_en, off_fa = format_subtitle_lines(cue, SubtitleDisplayMode.OFF)
    assert off_en == "" and off_fa == ""

    overlay = SubtitleOverlay()
    overlay.set_cue(cue)
    assert overlay.mode == SubtitleDisplayMode.DUAL
    assert overlay.cycle_mode() == SubtitleDisplayMode.FA
    assert overlay.cycle_mode() == SubtitleDisplayMode.EN
    assert overlay.cycle_mode() == SubtitleDisplayMode.OFF
    assert overlay.cycle_mode() == SubtitleDisplayMode.DUAL


def test_export_fa_srt_persian_and_bilingual(tmp_path):
    cues = [
        SubtitleCue(
            index=1,
            start_ms=1000,
            end_ms=3500,
            text="Where are we going?",
            translated_text="کجا داریم میریم؟",
        ),
        SubtitleCue(
            index=2,
            start_ms=4000,
            end_ms=6500,
            text="Follow me.",
            translated_text="دنبالم بیا.",
        ),
    ]

    fa_path = export_subtitles_srt(cues, tmp_path / "movie.fa.srt", bilingual=False)
    assert fa_path.is_file()
    fa_loaded = load_subtitle_file(str(fa_path))
    assert len(fa_loaded) == 2
    assert "کجا داریم میریم؟" in fa_loaded[0].text
    assert "Where are we going?" not in fa_loaded[0].text

    bi_path = export_subtitles_srt(cues, tmp_path / "movie.bilingual.fa.srt", bilingual=True)
    assert bi_path.is_file()
    bi_loaded = load_subtitle_file(str(bi_path))
    assert len(bi_loaded) == 2
    assert "Where are we going?" in bi_loaded[0].text
    assert "کجا داریم میریم؟" in bi_loaded[0].text


def test_missing_dll_graceful_fallback(qapp, monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "mpv":
            raise OSError("Could not find libmpv-2.dll")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    widget = MpvWidget(force_mock=False)
    try:
        assert widget.is_mock_mode is True
        assert "libmpv-2.dll" in widget.init_error
        widget.play()
        assert widget.is_paused is False
        widget.seek_absolute(12.5)
        assert widget.position_seconds == pytest.approx(12.5)
        widget.pause()
        assert widget.is_paused is True
    finally:
        widget.shutdown()


def test_window_instantiation_and_shortcuts(qapp, tmp_path):
    engine = _make_temp_engine(tmp_path)

    async def noop_models():
        return ["qwen3.5:9b"]

    engine.list_ollama_models = noop_models  # type: ignore[method-assign]

    win = MainWindow(
        config_path=str(tmp_path / "config.json"),
        force_mock_mpv=True,
        engine=engine,
    )
    win.show()
    qapp.processEvents()
    try:
        cues = _make_sample_cues(4)
        cues[0].translated_text = "خط اول آزمایشی"
        win.set_subtitle_cues(cues)
        win._mpv_widget.seek_absolute(1.0)
        qapp.processEvents()
        assert win._subtitle_overlay._pill.isVisible() is True

        # V cycles subtitle display mode
        assert win._subtitle_overlay.mode == SubtitleDisplayMode.DUAL
        win.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_V, Qt.KeyboardModifier.NoModifier))
        assert win._subtitle_overlay.mode == SubtitleDisplayMode.FA

        # G toggles side drawer
        assert win._side_drawer.isVisible() is False
        win.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_G, Qt.KeyboardModifier.NoModifier))
        assert win._side_drawer.isVisible() is True

        # Right seeks +5s (from 1.0s -> 6.0s)
        win.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier))
        assert win._mpv_widget.position_seconds == pytest.approx(6.0)
    finally:
        win.close()


def test_line_dialog_records_user_edit(qapp, tmp_path):
    engine = _make_temp_engine(tmp_path)
    cue = SubtitleCue(
        index=7,
        start_ms=10000,
        end_ms=13000,
        text="Break a leg tonight!",
        translated_text="امشب موفق باشی!",
    )
    dialog = LineDialog(
        cue=cue,
        engine=engine,
        project_id="test_movie",
        context_before=["You're up next."],
        available_models=["qwen3.5:9b"],
    )
    dialog.apply_explanation(
        LineExplanation(
            source_text=cue.text,
            natural_translation="امشب بترکون!",
            literal_translation="امشب پات بشکنه!",
            register_note="Colloquial theater idiom",
            idioms_and_slang=[{"phrase": "Break a leg", "meaning": "Good luck (موفق باشی)"}],
            model_used="qwen3.5:9b",
        )
    )
    assert "امشب بترکون!" in dialog._natural_label.text()
    assert dialog._idioms_list.count() == 1

    dialog._edit_box.setPlainText("امشب حسابی بترکون!")
    row_id = dialog.save_edit()
    assert row_id is not None and row_id > 0
    assert cue.translated_text == "امشب حسابی بترکون!"

    jsonl_path = tmp_path / "golden.jsonl"
    exported = engine.export_golden_dataset(str(jsonl_path))
    assert exported == 1
    content = jsonl_path.read_text(encoding="utf-8")
    assert "امشب حسابی بترکون!" in content
