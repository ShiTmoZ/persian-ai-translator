"""Pydantic models for the bilingual book translator & reader."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from translator_core import GenreProfile, GlossaryEntry, LineExplanation, Register


class BlockType(str, Enum):
    """Semantic classification of a structural block in a book."""

    HEADING = "heading"
    PARAGRAPH = "paragraph"
    CODE = "code"
    MATH = "math"
    TABLE = "table"
    IMAGE = "image"
    FOOTNOTE = "footnote"
    HEADER_FOOTER = "header_footer"


NON_TRANSLATABLE_BLOCK_TYPES = frozenset(
    {
        BlockType.CODE,
        BlockType.MATH,
        BlockType.TABLE,
        BlockType.IMAGE,
        BlockType.HEADER_FOOTER,
    }
)


class BookBlock(BaseModel):
    """A single structural block within a book chapter."""

    id: str
    book_id: str
    chapter_index: int
    order_index: int
    block_type: BlockType
    source_text: str = ""
    translated_text: str = ""
    html_fragment: str = ""
    asset_path: str = ""
    level: int = 0
    translatable: bool = True
    model_used: str = ""
    register_used: str = ""
    is_edited: bool = False
    meta_json: str = "{}"


class ChapterMeta(BaseModel):
    """Chapter metadata and progress counters."""

    book_id: str
    index: int
    title: str
    href: str = ""
    block_count: int = 0
    translatable_count: int = 0
    translated_count: int = 0


class BookMeta(BaseModel):
    """Top-level book metadata, translation progress, and batch job state."""

    id: str
    title: str
    author: str = ""
    format: Literal["epub", "pdf"]
    file_path: str
    assets_dir: str = ""
    chapter_count: int = 0
    block_count: int = 0
    translatable_count: int = 0
    translated_count: int = 0
    created_at: str = ""
    updated_at: str = ""
    batch_status: Literal["idle", "running", "completed", "stopped", "error"] = "idle"
    batch_total: int = 0
    batch_completed: int = 0
    batch_error: str = ""


class ParsedBook(BaseModel):
    """In-memory output returned by EPUB/PDF parsers prior to DB persistence."""

    title: str
    author: str = ""
    chapters: list[ChapterMeta]
    blocks: list[BookBlock]


class BookDetailResponse(BaseModel):
    """Book metadata along with its full table of contents."""

    book: BookMeta
    chapters: list[ChapterMeta]


class ChapterContentResponse(BaseModel):
    """Chapter blocks paired with book & chapter metadata."""

    book: BookMeta
    chapter: ChapterMeta
    chapters: list[ChapterMeta]
    blocks: list[BookBlock]


class TranslateBlocksRequest(BaseModel):
    """Request to translate a specific list of block IDs."""

    block_ids: list[str] = Field(min_length=1)
    register: Register | None = None
    genre_profile: GenreProfile | None = None
    two_pass: bool | None = None
    force_refresh: bool = False
    model_override: str | None = None


class UpdateBlockRequest(BaseModel):
    """Request to manually edit a block's Persian translation."""

    translated_text: str
    register: Register | None = None


class ExplainBlockRequest(BaseModel):
    """Optional overrides when requesting an idiom/register explanation."""

    register: Register | None = None


class BatchStartRequest(BaseModel):
    """Request to launch background full-book or multi-chapter translation."""

    chapter_indices: list[int] | None = None
    register: Register | None = None
    genre_profile: GenreProfile | None = None
    two_pass: bool | None = None
    force_refresh: bool = False
    model_override: str | None = None


class GlossaryCreateRequest(BaseModel):
    """Payload to create or update a book-scoped glossary entry."""

    source_term: str = Field(min_length=1)
    target_term: str = Field(min_length=1)
    note: str = ""


class GlossarySuggestRequest(BaseModel):
    """Request to extract glossary candidates from a book, chapter, or text snippet."""

    chapter_index: int | None = None
    text: str | None = None
    scope: Literal["book", "chapter"] = "book"


class ExplainBlockResponse(BaseModel):
    """Wrapper around translator_core LineExplanation."""

    block_id: str
    explanation: LineExplanation


class GlossaryListResponse(BaseModel):
    """List of glossary entries for a book."""

    book_id: str
    entries: list[GlossaryEntry]
