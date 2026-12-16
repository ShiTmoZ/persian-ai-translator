"""SQLite WAL storage for translation cache, project glossaries, and golden pairs."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from translator_core.models import (
    GlossaryEntry,
    ProviderType,
    Register,
    TranslationResult,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_cache_key(
    *,
    source_text: str,
    project_id: str,
    domain: str,
    register: Register,
    model_name: str,
    provider: ProviderType,
    two_pass: bool,
    context_before: list[str],
    context_after: list[str],
    glossary_hash: str,
    genre_profile: str = "general",
    custom_prompt_note: str = "",
) -> str:
    """Build a deterministic SHA-256 key for translation caching."""
    genre_val = genre_profile.value if hasattr(genre_profile, "value") else str(genre_profile)
    payload = json.dumps(
        {
            "source_text": source_text,
            "project_id": project_id,
            "domain": domain,
            "register": register.value,
            "model_name": model_name,
            "provider": provider.value,
            "two_pass": two_pass,
            "context_before": context_before,
            "context_after": context_after,
            "glossary_hash": glossary_hash,
            "genre_profile": genre_val,
            "custom_prompt_note": custom_prompt_note,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class TranslationStorage:
    """Thread-safe SQLite WAL backend for cache, glossaries, and golden pairs."""

    def __init__(self, db_path: str | Path = "data/translate.db") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            if self._db_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA busy_timeout=5000;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS translation_cache (
                    cache_key TEXT PRIMARY KEY,
                    source_text TEXT NOT NULL,
                    translated_text TEXT NOT NULL,
                    project_id TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    detected_register TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    provider_used TEXT NOT NULL,
                    two_pass_used INTEGER NOT NULL DEFAULT 0,
                    draft_text TEXT,
                    used_uncensored_fallback INTEGER NOT NULL DEFAULT 0,
                    qa_warnings_json TEXT NOT NULL DEFAULT '[]',
                    qa_repaired INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )
            existing_cols = {
                row["name"]
                for row in cur.execute("PRAGMA table_info(translation_cache);").fetchall()
            }
            if "qa_warnings_json" not in existing_cols:
                cur.execute(
                    "ALTER TABLE translation_cache ADD COLUMN qa_warnings_json TEXT NOT NULL DEFAULT '[]';"
                )
            if "qa_repaired" not in existing_cols:
                cur.execute(
                    "ALTER TABLE translation_cache ADD COLUMN qa_repaired INTEGER NOT NULL DEFAULT 0;"
                )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS glossary (
                    project_id TEXT NOT NULL,
                    source_term TEXT NOT NULL,
                    target_term TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (project_id, source_term)
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS golden_pairs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_text TEXT NOT NULL,
                    original_translation TEXT NOT NULL DEFAULT '',
                    edited_translation TEXT NOT NULL,
                    project_id TEXT NOT NULL DEFAULT 'default',
                    domain TEXT NOT NULL DEFAULT 'general',
                    register TEXT NOT NULL DEFAULT 'auto',
                    context_json TEXT NOT NULL DEFAULT '[]',
                    quality INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_project ON translation_cache(project_id);"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_golden_quality ON golden_pairs(quality);"
            )
            self._conn.commit()

    def get_cached_translation(self, cache_key: str) -> TranslationResult | None:
        """Fetch a cached TranslationResult by key if present."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT source_text, translated_text, detected_register, model_used,
                       provider_used, two_pass_used, draft_text, used_uncensored_fallback,
                       qa_warnings_json, qa_repaired
                FROM translation_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        try:
            qa_warnings = json.loads(row["qa_warnings_json"] or "[]")
            if not isinstance(qa_warnings, list):
                qa_warnings = []
        except json.JSONDecodeError:
            qa_warnings = []
        return TranslationResult(
            source_text=row["source_text"],
            translated_text=row["translated_text"],
            detected_register=Register(row["detected_register"]),
            model_used=row["model_used"],
            provider_used=ProviderType(row["provider_used"]),
            two_pass_used=bool(row["two_pass_used"]),
            draft_text=row["draft_text"],
            used_uncensored_fallback=bool(row["used_uncensored_fallback"]),
            from_cache=True,
            latency_ms=0,
            qa_warnings=[str(w) for w in qa_warnings],
            qa_repaired=bool(row["qa_repaired"]),
        )

    def put_cached_translation(self, cache_key: str, project_id: str, domain: str, result: TranslationResult) -> None:
        """Insert or replace a cached translation record."""
        qa_warnings_json = json.dumps(result.qa_warnings, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO translation_cache (
                    cache_key, source_text, translated_text, project_id, domain,
                    detected_register, model_used, provider_used, two_pass_used,
                    draft_text, used_uncensored_fallback, qa_warnings_json, qa_repaired, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    translated_text = excluded.translated_text,
                    detected_register = excluded.detected_register,
                    model_used = excluded.model_used,
                    provider_used = excluded.provider_used,
                    two_pass_used = excluded.two_pass_used,
                    draft_text = excluded.draft_text,
                    used_uncensored_fallback = excluded.used_uncensored_fallback,
                    qa_warnings_json = excluded.qa_warnings_json,
                    qa_repaired = excluded.qa_repaired,
                    created_at = excluded.created_at
                """,
                (
                    cache_key,
                    result.source_text,
                    result.translated_text,
                    project_id,
                    domain,
                    result.detected_register.value,
                    result.model_used,
                    result.provider_used.value,
                    int(result.two_pass_used),
                    result.draft_text,
                    int(result.used_uncensored_fallback),
                    qa_warnings_json,
                    int(result.qa_repaired),
                    _utc_now_iso(),
                ),
            )
            self._conn.commit()

    def get_glossary(self, project_id: str) -> list[GlossaryEntry]:
        """Return all glossary entries for a project ordered by source_term."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT source_term, target_term, note, project_id
                FROM glossary
                WHERE project_id = ?
                ORDER BY LOWER(source_term) ASC
                """,
                (project_id,),
            ).fetchall()
        return [
            GlossaryEntry(
                source_term=row["source_term"],
                target_term=row["target_term"],
                note=row["note"],
                project_id=row["project_id"],
            )
            for row in rows
        ]

    def get_glossary_hash(self, project_id: str) -> str:
        """Return a stable hash of the project's glossary for cache invalidation."""
        entries = self.get_glossary(project_id)
        if not entries:
            return "empty"
        serialized = json.dumps(
            [(e.source_term, e.target_term, e.note) for e in entries],
            ensure_ascii=False,
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]

    def upsert_glossary_entry(self, entry: GlossaryEntry) -> None:
        """Insert or update a glossary entry."""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO glossary (project_id, source_term, target_term, note, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(project_id, source_term) DO UPDATE SET
                    target_term = excluded.target_term,
                    note = excluded.note,
                    updated_at = excluded.updated_at
                """,
                (
                    entry.project_id,
                    entry.source_term.strip(),
                    entry.target_term.strip(),
                    entry.note.strip(),
                    _utc_now_iso(),
                ),
            )
            self._conn.commit()

    def delete_glossary_entry(self, project_id: str, source_term: str) -> None:
        """Delete a glossary entry by project_id and source_term."""
        with self._lock:
            self._conn.execute(
                "DELETE FROM glossary WHERE project_id = ? AND source_term = ?",
                (project_id, source_term.strip()),
            )
            self._conn.commit()

    def record_golden_pair(
        self,
        *,
        source_text: str,
        edited_translation: str,
        project_id: str = "default",
        domain: str = "general",
        register: Register = Register.AUTO,
        original_translation: str = "",
        context_before: list[str] | None = None,
        quality: int = 1,
    ) -> int:
        """Store a user-edited translation pair for fine-tuning and return row id."""
        ctx_json = json.dumps(context_before or [], ensure_ascii=False)
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO golden_pairs (
                    source_text, original_translation, edited_translation,
                    project_id, domain, register, context_json, quality, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_text,
                    original_translation,
                    edited_translation,
                    project_id,
                    domain,
                    register.value if isinstance(register, Register) else str(register),
                    ctx_json,
                    quality,
                    _utc_now_iso(),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def export_golden_dataset(self, output_jsonl: str | Path, min_quality: int = 1) -> int:
        """Export golden pairs with quality >= min_quality to JSONL. Returns row count."""
        out_path = Path(output_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, source_text, original_translation, edited_translation,
                       project_id, domain, register, context_json, quality, created_at
                FROM golden_pairs
                WHERE quality >= ?
                ORDER BY id ASC
                """,
                (min_quality,),
            ).fetchall()

        count = 0
        with out_path.open("w", encoding="utf-8") as fh:
            for row in rows:
                try:
                    ctx = json.loads(row["context_json"])
                except json.JSONDecodeError:
                    ctx = []
                record = {
                    "id": row["id"],
                    "source_text": row["source_text"],
                    "original_translation": row["original_translation"],
                    "edited_translation": row["edited_translation"],
                    "project_id": row["project_id"],
                    "domain": row["domain"],
                    "register": row["register"],
                    "context": ctx,
                    "quality": row["quality"],
                    "created_at": row["created_at"],
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
        return count

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            self._conn.close()
