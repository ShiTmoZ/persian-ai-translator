"""Tests for config_store and SQLite WAL storage."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from translator_core.config_store import load_config, save_config
from translator_core.models import (
    GlossaryEntry,
    ProviderType,
    Register,
    TranslationConfig,
    TranslationResult,
)
from translator_core.storage import TranslationStorage, build_cache_key


def test_config_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "nested" / "config.json"
    default_cfg = load_config(cfg_path)
    assert default_cfg.primary_model == "qwen3.5:9b"
    assert default_cfg.provider == ProviderType.OLLAMA

    custom = TranslationConfig(
        provider=ProviderType.OPENAI_COMPAT,
        api_base_url="http://localhost:8080/v1",
        api_model="custom-model",
        two_pass=True,
        register=Register.LITERARY,
        temperature=0.4,
    )
    save_config(custom, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded == custom


def test_storage_wal_cache_glossary_and_golden(tmp_path: Path) -> None:
    db_path = tmp_path / "translate.db"
    storage = TranslationStorage(db_path)
    try:
        with sqlite3.connect(db_path) as conn:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert str(mode).lower() == "wal"

        # Glossary CRUD and hash change
        assert storage.get_glossary_hash("proj1") == "empty"
        storage.upsert_glossary_entry(
            GlossaryEntry(
                source_term="Winterfell",
                target_term="وینترفل",
                note="castle",
                project_id="proj1",
            )
        )
        entries = storage.get_glossary("proj1")
        assert len(entries) == 1
        assert entries[0].target_term == "وینترفل"
        hash1 = storage.get_glossary_hash("proj1")
        assert hash1 != "empty"

        # Cache put/get
        key = build_cache_key(
            source_text="Winter is coming.",
            project_id="proj1",
            domain="book",
            register=Register.LITERARY,
            model_name="qwen2.5:14b",
            provider=ProviderType.OLLAMA,
            two_pass=False,
            context_before=[],
            context_after=[],
            glossary_hash=hash1,
        )
        assert storage.get_cached_translation(key) is None
        res = TranslationResult(
            source_text="Winter is coming.",
            translated_text="زمستان در راه است.",
            detected_register=Register.LITERARY,
            model_used="qwen2.5:14b",
            provider_used=ProviderType.OLLAMA,
        )
        storage.put_cached_translation(key, "proj1", "book", res)
        cached = storage.get_cached_translation(key)
        assert cached is not None
        assert cached.from_cache is True
        assert cached.translated_text == "زمستان در راه است."

        # Delete glossary entry
        storage.delete_glossary_entry("proj1", "Winterfell")
        assert storage.get_glossary("proj1") == []

        # Golden pairs + quality filtering export
        id1 = storage.record_golden_pair(
            source_text="Don't sweat it.",
            original_translation="عرق نکن.",
            edited_translation="نگرانش نباش، حله.",
            project_id="movie1",
            domain="subtitle",
            register=Register.COLLOQUIAL,
            context_before=["Are we late?"],
            quality=2,
        )
        id2 = storage.record_golden_pair(
            source_text="Low quality note",
            edited_translation="یادداشت",
            quality=0,
        )
        assert id1 > 0 and id2 > id1

        out_jsonl = tmp_path / "golden.jsonl"
        exported = storage.export_golden_dataset(out_jsonl, min_quality=1)
        assert exported == 1
        lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["edited_translation"] == "نگرانش نباش، حله."
        assert rec["context"] == ["Are we late?"]
        assert rec["register"] == "colloquial"
    finally:
        storage.close()
