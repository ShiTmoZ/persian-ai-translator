"""Tests for subtitle I/O, RTL markers, FFmpeg probing mocks, and CLI."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from translator_core import cli
from translator_core.config_store import save_config
from translator_core.models import Register, TranslationConfig
from translator_core.storage import TranslationStorage
from translator_core.subtitles import (
    SubtitleCue,
    ensure_rtl_text,
    extract_embedded_subtitle,
    load_subtitle_file,
    probe_embedded_subtitles,
    save_subtitle_file,
)


def test_subtitle_load_and_bilingual_rtl_save(tmp_path: Path) -> None:
    srt_in = tmp_path / "sample.srt"
    srt_in.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nHello there!\n\n"
        "2\n00:00:04,000 --> 00:00:06,000\nHow are you?\n",
        encoding="utf-8-sig",
    )
    cues = load_subtitle_file(srt_in)
    assert len(cues) == 2
    assert cues[0].start_ms == 1000
    assert cues[0].text == "Hello there!"

    cues[0].translated_text = "سلام!"
    cues[1].translated_text = "حالت چطوره؟"

    fa_only = tmp_path / "out.fa.srt"
    save_subtitle_file(cues, fa_only, bilingual=False)
    fa_loaded = load_subtitle_file(fa_only)
    assert "\u202bسلام!\u202c" in fa_loaded[0].text

    dual_path = tmp_path / "out.dual.srt"
    save_subtitle_file(cues, dual_path, bilingual=True)
    dual_text = dual_path.read_text(encoding="utf-8")
    assert "Hello there!" in dual_text
    assert "\u202bسلام!\u202c" in dual_text
    assert ensure_rtl_text("ASCII only") == "ASCII only"


def test_probe_and_extract_embedded_subtitles(tmp_path: Path) -> None:
    fake_video = tmp_path / "movie.mkv"
    fake_video.write_bytes(b"fake-mkv")

    ffprobe_json = json.dumps(
        {
            "streams": [
                {"index": 2, "codec_name": "subrip", "tags": {"language": "eng", "title": "English"}},
                {"index": 3, "codec_name": "ass", "tags": {"language": "per"}},
            ]
        }
    )

    def fake_run(cmd: list[str], capture_output: bool, text: bool, check: bool):
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 0, stdout=ffprobe_json, stderr="")
        out_file = Path(cmd[-1])
        out_file.write_text("1\n00:00:00,000 --> 00:00:01,000\nExtracted\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with patch("translator_core.subtitles.subprocess.run", side_effect=fake_run):
        tracks = probe_embedded_subtitles(fake_video)
        assert len(tracks) == 2
        assert tracks[0]["track_index"] == 2
        assert tracks[0]["language"] == "eng"

        extracted = extract_embedded_subtitle(fake_video, 2, tmp_path / "sub" / "eng.srt")
        assert extracted.exists()
        assert "Extracted" in extracted.read_text(encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        probe_embedded_subtitles(tmp_path / "missing.mkv")


def test_cli_export_golden(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "cli.db"
    cfg_path = tmp_path / "config.json"
    save_config(TranslationConfig(db_path=str(db_path)), cfg_path)

    storage = TranslationStorage(db_path)
    storage.record_golden_pair(
        source_text="See ya!",
        edited_translation="می‌بینمت!",
        register=Register.COLLOQUIAL,
    )
    storage.close()

    out_jsonl = tmp_path / "out.jsonl"
    rc = cli.main(["--config", str(cfg_path), "export-golden", str(out_jsonl)])
    assert rc == 0
    assert out_jsonl.exists()
    captured = capsys.readouterr().out
    assert "Exported 1 golden pairs" in captured
