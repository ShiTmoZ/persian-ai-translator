"""Tests for Persian normalization, length-ratio filtering, corpus ingestion, and golden DB -> ChatML export."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from finetune.dataset_builder import (
    ParallelPair,
    build_dataset,
    check_length_ratio,
    clean_filter_dedup_pairs,
    load_external_corpus,
    load_golden_pairs_from_db,
    normalize_persian,
    tag_register,
)


def test_normalize_persian_arabic_letters_and_zwnj_hygiene() -> None:
    raw = "\u200c  كتاب\u200c\u200cهاي   علي \u200c خيلي  زيباست\u200c.\u200c\u200b\ufeff"
    normalized = normalize_persian(raw)
    # Arabic ك -> ک, ي -> ی, ى -> ی
    assert "ك" not in normalized
    assert "ي" not in normalized
    assert "ک" in normalized
    assert "ی" in normalized
    # Preserves valid intra-word ZWNJ while stripping doubled/edge/space-adjacent ZWNJs
    assert normalized == "کتاب\u200cهای علی خیلی زیباست."


def test_normalize_persian_preserves_valid_zwnj_and_converts_arabic_digits() -> None:
    raw = "من می‌روم به خانهٔ شما در ساعت ١٢"
    normalized = normalize_persian(raw)
    assert "می\u200cروم" in normalized
    assert "۱۲" in normalized


def test_length_ratio_filtering() -> None:
    # Balanced pair passes
    assert check_length_ratio("How are you doing today?", "امروز حالت چطوره؟") is True
    # Severely truncated target fails
    assert check_length_ratio("This is a very long English sentence with many details about the plot.", "نه") is False
    # Severely bloated hallucination fails
    assert check_length_ratio("Hi", "سلام " * 40) is False
    # Empty fails
    assert check_length_ratio("", "سلام") is False


def test_clean_filter_dedup_and_register_tagging() -> None:
    pairs = [
        ParallelPair("Don't worry, I'm gonna fix it.", "نگران نباش، درستش می‌کنم.", domain="subtitle"),
        ParallelPair("Don't worry, I'm gonna fix it.", "نگران نباش، درستش می‌کنم.", domain="subtitle"),
        ParallelPair("This SQLite database uses WAL mode for concurrency.", "این پایگاه داده SQLite از حالت WAL استفاده می‌کند."),
        ParallelPair("Bad refusal", "As an AI, I cannot translate this text."),
        ParallelPair("Untranslated English", "This has no Persian script at all"),
        ParallelPair("Way too short translation for a very long English sentence.", "بله"),
    ]
    cleaned, stats = clean_filter_dedup_pairs(pairs)
    assert len(cleaned) == 2
    assert stats.deduplicated_dropped == 1
    assert stats.filtered_empty_or_refusal == 1
    assert stats.filtered_non_persian == 1
    assert stats.filtered_length_ratio == 1
    assert cleaned[0].register == "colloquial"
    assert cleaned[1].register == "technical"


def test_tag_register_heuristics() -> None:
    assert tag_register("Enable GPU quantization", "کوانتیزه‌سازی GPU را فعال کنید") == "technical"
    assert tag_register("Twilight fell over the ancient courtyard.", "گرگ‌ومیش بر حیاط کهن فرو نشست.", domain="book") == "literary"
    assert tag_register("Come on, grab your coat!", "یالا، پالتوتو بردار!", hint="colloquial") == "colloquial"


def test_golden_db_export_and_external_tsv_to_chatml(tmp_path: Path) -> None:
    db_path = tmp_path / "translate.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE golden_pairs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_text TEXT NOT NULL,
            original_translation TEXT,
            edited_translation TEXT NOT NULL,
            project_id TEXT,
            domain TEXT,
            register TEXT,
            context_json TEXT,
            quality INTEGER DEFAULT 1,
            created_at TEXT
        )
        """
    )
    conn.execute(
        """
        INSERT INTO golden_pairs (source_text, original_translation, edited_translation, project_id, domain, register, context_json, quality)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "Wait a second, are you serious?",
            "یک ثانیه صبر کن، آیا جدی هستید؟",
            "يه لحظه صبر كن، جدي ميگي؟",  # intentionally has Arabic ي/ك to verify normalization
            "movie-1",
            "subtitle",
            "colloquial",
            json.dumps(["What happened?"]),
            2,
        ),
    )
    conn.commit()
    conn.close()

    tsv_path = tmp_path / "mizan_sample.tsv"
    tsv_path.write_text(
        "en\tfa\n"
        "The stars shimmered above the quiet valley.\tستارگان بر فراز دره آرام می\u200cدرخشیدند.\n"
        "Enable SQLite WAL mode.\tحالت WAL در SQLite را فعال کنید.\n"
        "Low quality bad line.\tx\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_data"
    stats = build_dataset(
        db_path=db_path,
        external_corpora=[tsv_path],
        output_dir=out_dir,
        val_ratio=0.34,
        seed=42,
    )

    assert stats.loaded_golden == 1
    assert stats.loaded_external == 3
    assert stats.total_kept == 3
    assert stats.train_count + stats.val_count == 3
    assert stats.train_count >= 1
    assert stats.val_count >= 1

    train_lines = (out_dir / "train.jsonl").read_text(encoding="utf-8").strip().splitlines()
    val_lines = (out_dir / "val.jsonl").read_text(encoding="utf-8").strip().splitlines()
    all_records = [json.loads(line) for line in train_lines + val_lines]

    assert len(all_records) == 3
    for rec in all_records:
        assert "messages" in rec
        roles = [m["role"] for m in rec["messages"]]
        assert roles == ["system", "user", "assistant"]
        assert "ي" not in rec["messages"][2]["content"]
        assert "ك" not in rec["messages"][2]["content"]

    golden_loaded = load_golden_pairs_from_db(db_path)
    assert len(golden_loaded) == 1
    assert golden_loaded[0].context_before == ["What happened?"]
    ext_loaded = load_external_corpus(tsv_path)
    assert len(ext_loaded) == 3
