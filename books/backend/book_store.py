"""SQLite persistence layer for parsed books, chapters, blocks, and batch state."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from books.backend.models import BlockType, BookBlock, BookMeta, ChapterMeta


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class BookStore:
    """Thread-safe SQLite store (WAL mode) for `data/books.db`."""

    def __init__(self, db_path: str | Path = "data/books.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS books (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    author TEXT NOT NULL DEFAULT '',
                    format TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    assets_dir TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    batch_status TEXT NOT NULL DEFAULT 'idle',
                    batch_total INTEGER NOT NULL DEFAULT 0,
                    batch_completed INTEGER NOT NULL DEFAULT 0,
                    batch_error TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS chapters (
                    book_id TEXT NOT NULL,
                    chapter_index INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    href TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (book_id, chapter_index),
                    FOREIGN KEY (book_id) REFERENCES books(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS blocks (
                    id TEXT PRIMARY KEY,
                    book_id TEXT NOT NULL,
                    chapter_index INTEGER NOT NULL,
                    order_index INTEGER NOT NULL,
                    block_type TEXT NOT NULL,
                    source_text TEXT NOT NULL DEFAULT '',
                    translated_text TEXT NOT NULL DEFAULT '',
                    html_fragment TEXT NOT NULL DEFAULT '',
                    asset_path TEXT NOT NULL DEFAULT '',
                    level INTEGER NOT NULL DEFAULT 0,
                    translatable INTEGER NOT NULL DEFAULT 1,
                    model_used TEXT NOT NULL DEFAULT '',
                    register_used TEXT NOT NULL DEFAULT '',
                    is_edited INTEGER NOT NULL DEFAULT 0,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY (book_id) REFERENCES books(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_blocks_book_chapter
                    ON blocks(book_id, chapter_index, order_index);
                """
            )

    def create_book(
        self,
        book_id: str,
        title: str,
        author: str,
        book_format: str,
        file_path: str,
        assets_dir: str,
        chapters: list[ChapterMeta],
        blocks: list[BookBlock],
    ) -> BookMeta:
        """Persist a newly parsed book along with all chapters and blocks."""
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO books (
                    id, title, author, format, file_path, assets_dir,
                    created_at, updated_at, batch_status, batch_total, batch_completed, batch_error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'idle', 0, 0, '')
                """,
                (book_id, title, author, book_format, file_path, assets_dir, now, now),
            )
            conn.executemany(
                """
                INSERT INTO chapters (book_id, chapter_index, title, href)
                VALUES (?, ?, ?, ?)
                """,
                [(book_id, ch.index, ch.title, ch.href) for ch in chapters],
            )
            conn.executemany(
                """
                INSERT INTO blocks (
                    id, book_id, chapter_index, order_index, block_type,
                    source_text, translated_text, html_fragment, asset_path,
                    level, translatable, model_used, register_used, is_edited, meta_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        b.id,
                        book_id,
                        b.chapter_index,
                        b.order_index,
                        b.block_type.value,
                        b.source_text,
                        b.translated_text,
                        b.html_fragment,
                        b.asset_path,
                        b.level,
                        1 if b.translatable else 0,
                        b.model_used,
                        b.register_used,
                        1 if b.is_edited else 0,
                        b.meta_json,
                    )
                    for b in blocks
                ],
            )
        book = self.get_book(book_id)
        if book is None:
            raise RuntimeError(f"Failed to retrieve created book {book_id}")
        return book

    def _row_to_book(self, row: sqlite3.Row) -> BookMeta:
        return BookMeta(
            id=row["id"],
            title=row["title"],
            author=row["author"],
            format=row["format"],
            file_path=row["file_path"],
            assets_dir=row["assets_dir"],
            chapter_count=row["chapter_count"] or 0,
            block_count=row["block_count"] or 0,
            translatable_count=row["translatable_count"] or 0,
            translated_count=row["translated_count"] or 0,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            batch_status=row["batch_status"],
            batch_total=row["batch_total"],
            batch_completed=row["batch_completed"],
            batch_error=row["batch_error"],
        )

    def _row_to_block(self, row: sqlite3.Row) -> BookBlock:
        return BookBlock(
            id=row["id"],
            book_id=row["book_id"],
            chapter_index=row["chapter_index"],
            order_index=row["order_index"],
            block_type=BlockType(row["block_type"]),
            source_text=row["source_text"],
            translated_text=row["translated_text"],
            html_fragment=row["html_fragment"],
            asset_path=row["asset_path"],
            level=row["level"],
            translatable=bool(row["translatable"]),
            model_used=row["model_used"],
            register_used=row["register_used"],
            is_edited=bool(row["is_edited"]),
            meta_json=row["meta_json"],
        )

    def list_books(self) -> list[BookMeta]:
        """List all uploaded books ordered by creation time descending."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    b.*,
                    (SELECT COUNT(*) FROM chapters c WHERE c.book_id = b.id) AS chapter_count,
                    (SELECT COUNT(*) FROM blocks bl WHERE bl.book_id = b.id) AS block_count,
                    (SELECT COUNT(*) FROM blocks bl WHERE bl.book_id = b.id AND bl.translatable = 1) AS translatable_count,
                    (SELECT COUNT(*) FROM blocks bl WHERE bl.book_id = b.id AND bl.translatable = 1 AND bl.translated_text != '') AS translated_count
                FROM books b
                ORDER BY b.created_at DESC
                """
            ).fetchall()
            return [self._row_to_book(r) for r in rows]

    def get_book(self, book_id: str) -> BookMeta | None:
        """Fetch a single book with aggregated chapter/block counts."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    b.*,
                    (SELECT COUNT(*) FROM chapters c WHERE c.book_id = b.id) AS chapter_count,
                    (SELECT COUNT(*) FROM blocks bl WHERE bl.book_id = b.id) AS block_count,
                    (SELECT COUNT(*) FROM blocks bl WHERE bl.book_id = b.id AND bl.translatable = 1) AS translatable_count,
                    (SELECT COUNT(*) FROM blocks bl WHERE bl.book_id = b.id AND bl.translatable = 1 AND bl.translated_text != '') AS translated_count
                FROM books b
                WHERE b.id = ?
                """,
                (book_id,),
            ).fetchone()
            return self._row_to_book(row) if row else None

    def delete_book(self, book_id: str) -> bool:
        """Delete a book and cascade-remove its chapters and blocks."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM books WHERE id = ?", (book_id,))
            return cur.rowcount > 0

    def get_chapters(self, book_id: str) -> list[ChapterMeta]:
        """Fetch table of contents for a book with per-chapter progress."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.book_id,
                    c.chapter_index,
                    c.title,
                    c.href,
                    COUNT(bl.id) AS block_count,
                    SUM(CASE WHEN bl.translatable = 1 THEN 1 ELSE 0 END) AS translatable_count,
                    SUM(CASE WHEN bl.translatable = 1 AND bl.translated_text != '' THEN 1 ELSE 0 END) AS translated_count
                FROM chapters c
                LEFT JOIN blocks bl
                    ON bl.book_id = c.book_id AND bl.chapter_index = c.chapter_index
                WHERE c.book_id = ?
                GROUP BY c.book_id, c.chapter_index, c.title, c.href
                ORDER BY c.chapter_index ASC
                """,
                (book_id,),
            ).fetchall()
            return [
                ChapterMeta(
                    book_id=r["book_id"],
                    index=r["chapter_index"],
                    title=r["title"],
                    href=r["href"],
                    block_count=r["block_count"] or 0,
                    translatable_count=r["translatable_count"] or 0,
                    translated_count=r["translated_count"] or 0,
                )
                for r in rows
            ]

    def get_chapter_blocks(self, book_id: str, chapter_index: int) -> list[BookBlock]:
        """Fetch ordered blocks for a single chapter."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM blocks
                WHERE book_id = ? AND chapter_index = ?
                ORDER BY order_index ASC
                """,
                (book_id, chapter_index),
            ).fetchall()
            return [self._row_to_block(r) for r in rows]

    def get_all_blocks(self, book_id: str) -> list[BookBlock]:
        """Fetch all ordered blocks across all chapters for a book."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM blocks
                WHERE book_id = ?
                ORDER BY chapter_index ASC, order_index ASC
                """,
                (book_id,),
            ).fetchall()
            return [self._row_to_block(r) for r in rows]

    def get_block(self, book_id: str, block_id: str) -> BookBlock | None:
        """Fetch a single block by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM blocks WHERE book_id = ? AND id = ?",
                (book_id, block_id),
            ).fetchone()
            return self._row_to_block(row) if row else None

    def get_blocks_by_ids(self, book_id: str, block_ids: list[str]) -> list[BookBlock]:
        """Fetch specific blocks preserving document order."""
        if not block_ids:
            return []
        placeholders = ",".join("?" for _ in block_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM blocks
                WHERE book_id = ? AND id IN ({placeholders})
                ORDER BY chapter_index ASC, order_index ASC
                """,
                (book_id, *block_ids),
            ).fetchall()
            return [self._row_to_block(r) for r in rows]

    def update_block_translation(
        self,
        book_id: str,
        block_id: str,
        translated_text: str,
        model_used: str = "",
        register_used: str = "",
        is_edited: bool = False,
    ) -> BookBlock | None:
        """Update translated text and metadata for a block."""
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE blocks
                SET translated_text = ?,
                    model_used = CASE WHEN ? != '' THEN ? ELSE model_used END,
                    register_used = CASE WHEN ? != '' THEN ? ELSE register_used END,
                    is_edited = ?
                WHERE book_id = ? AND id = ?
                """,
                (
                    translated_text,
                    model_used,
                    model_used,
                    register_used,
                    register_used,
                    1 if is_edited else 0,
                    book_id,
                    block_id,
                ),
            )
            if cur.rowcount == 0:
                return None
            conn.execute(
                "UPDATE books SET updated_at = ? WHERE id = ?",
                (now, book_id),
            )
        return self.get_block(book_id, block_id)

    def update_batch_state(
        self,
        book_id: str,
        status: str,
        total: int | None = None,
        completed: int | None = None,
        error: str | None = None,
    ) -> None:
        """Update batch translation progress fields for a book."""
        now = _utc_now()
        with self._connect() as conn:
            fields = ["batch_status = ?", "updated_at = ?"]
            params: list[object] = [status, now]
            if total is not None:
                fields.append("batch_total = ?")
                params.append(total)
            if completed is not None:
                fields.append("batch_completed = ?")
                params.append(completed)
            if error is not None:
                fields.append("batch_error = ?")
                params.append(error)
            params.append(book_id)
            conn.execute(
                f"UPDATE books SET {', '.join(fields)} WHERE id = ?",
                tuple(params),
            )
