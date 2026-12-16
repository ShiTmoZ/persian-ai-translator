"""FastAPI application for the Bilingual Book Translator & Reader."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Literal
from uuid import uuid4

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from books.backend.book_store import BookStore
from books.backend.epub_parser import export_epub, parse_epub
from books.backend.models import (
    BatchStartRequest,
    BookBlock,
    BookDetailResponse,
    BookMeta,
    ChapterContentResponse,
    ChapterMeta,
    ExplainBlockRequest,
    ExplainBlockResponse,
    GlossaryCreateRequest,
    GlossaryListResponse,
    GlossarySuggestRequest,
    TranslateBlocksRequest,
    UpdateBlockRequest,
)
from books.backend.pdf_exporter import export_html, export_pdf, find_msedge
from books.backend.pdf_parser import parse_pdf
from translator_core import (
    GenreProfile,
    GlossaryEntry,
    ProviderType,
    Register,
    TranslationConfig,
    TranslationEngine,
    TranslationRequest,
    load_config,
    save_config,
)

_DEFAULT_FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return cleaned or "book"


def _resolve_register(raw: str | Register | None, fallback: Register) -> Register:
    if isinstance(raw, Register):
        return raw
    if isinstance(raw, str) and raw:
        try:
            return Register(raw)
        except ValueError:
            pass
    return fallback if fallback != Register.AUTO else Register.LITERARY


def _neighbor_context(
    chapter_blocks: list[BookBlock],
    target_idx: int,
    window: int,
) -> tuple[list[str], list[str]]:
    if window <= 0:
        return [], []
    before: list[str] = []
    i = target_idx - 1
    while i >= 0 and len(before) < window:
        blk = chapter_blocks[i]
        if blk.translatable and blk.source_text.strip():
            before.append(blk.source_text.strip())
        i -= 1
    before.reverse()

    after: list[str] = []
    j = target_idx + 1
    while j < len(chapter_blocks) and len(after) < window:
        blk = chapter_blocks[j]
        if blk.translatable and blk.source_text.strip():
            after.append(blk.source_text.strip())
        j += 1
    return before, after


def create_app(
    books_db_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    engine: TranslationEngine | None = None,
    frontend_dist: str | Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI app for books translation & reading."""
    resolved_data_dir = Path(data_dir or os.environ.get("BOOKS_DATA_DIR", "data"))
    resolved_books_db = Path(books_db_path or os.environ.get("BOOKS_DB_PATH", resolved_data_dir / "books.db"))
    resolved_config_path = Path(config_path or os.environ.get("TRANSLATOR_CONFIG_PATH", resolved_data_dir / "config.json"))
    resolved_dist = Path(frontend_dist) if frontend_dist is not None else _DEFAULT_FRONTEND_DIST

    files_root = resolved_data_dir / "books_files"
    assets_root = resolved_data_dir / "books_assets"
    exports_root = resolved_data_dir / "books_exports"
    files_root.mkdir(parents=True, exist_ok=True)
    assets_root.mkdir(parents=True, exist_ok=True)
    exports_root.mkdir(parents=True, exist_ok=True)

    store = BookStore(resolved_books_db)
    owns_engine = engine is None
    if engine is None:
        cfg = load_config(str(resolved_config_path))
        if cfg.db_path == "data/translate.db" and resolved_data_dir != Path("data"):
            cfg.db_path = str(resolved_data_dir / "translate.db")
        active_engine = TranslationEngine(cfg)
    else:
        active_engine = engine

    batch_tasks: dict[str, asyncio.Task[None]] = {}
    batch_subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = {}

    def _broadcast_event(book_id: str, event_type: str, payload: dict[str, Any]) -> None:
        queues = batch_subscribers.get(book_id)
        if not queues:
            return
        msg = {"event": event_type, "data": payload}
        for q in list(queues):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                pass

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            for task in list(batch_tasks.values()):
                if not task.done():
                    task.cancel()
            if owns_engine:
                await active_engine.aclose()

    app = FastAPI(title="Bilingual Book Translator & Reader", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Expose internals on app.state for tests/inspection
    app.state.store = store
    app.state.engine = active_engine

    def _require_book(book_id: str) -> BookMeta:
        book = store.get_book(book_id)
        if book is None:
            raise HTTPException(status_code=404, detail=f"Book '{book_id}' not found")
        return book

    async def _translate_single_block(
        book_id: str,
        block: BookBlock,
        chapter_blocks: list[BookBlock],
        chapter_pos: int,
        register: Register | None,
        two_pass: bool | None,
        force_refresh: bool,
        model_override: str | None,
        genre_profile: GenreProfile | None = None,
    ) -> BookBlock:
        if not block.translatable or not block.source_text.strip():
            return block
        ctx_win = active_engine.config.context_window
        ctx_before, ctx_after = _neighbor_context(chapter_blocks, chapter_pos, ctx_win)
        req = TranslationRequest(
            text=block.source_text,
            project_id=book_id,
            domain="book",
            context_before=ctx_before,
            context_after=ctx_after,
            register=register,
            genre_profile=genre_profile,
            two_pass=two_pass,
            force_refresh=force_refresh,
            model_override=model_override,
        )
        res = await active_engine.translate(req)
        updated = store.update_block_translation(
            book_id=book_id,
            block_id=block.id,
            translated_text=res.translated_text,
            model_used=res.model_used,
            register_used=res.detected_register.value,
            is_edited=False,
        )
        return updated or block

    # ------------------------------------------------------------------
    # Health, Settings, Models
    # ------------------------------------------------------------------

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        engine_health = await active_engine.health_check()
        return {
            "status": "ok",
            "engine": engine_health,
            "edge_available": bool(find_msedge()),
        }

    @app.get("/api/models")
    async def list_models() -> dict[str, Any]:
        models = await active_engine.list_ollama_models()
        cfg = active_engine.config
        return {
            "models": models,
            "primary_model": cfg.primary_model,
            "draft_model": cfg.draft_model,
            "fast_model": cfg.fast_model,
            "uncensored_model": cfg.uncensored_model,
            "analysis_model": cfg.analysis_model,
        }

    @app.get("/api/runtime")
    async def runtime_status() -> dict[str, Any]:
        running = await active_engine.get_runtime_status()
        return {"running_models": running}

    @app.get("/api/settings")
    async def get_settings() -> TranslationConfig:
        return active_engine.config

    @app.put("/api/settings")
    async def update_settings(new_config: TranslationConfig) -> TranslationConfig:
        save_config(new_config, str(resolved_config_path))
        active_engine.update_config(new_config)
        return active_engine.config

    # ------------------------------------------------------------------
    # Books CRUD & Chapters
    # ------------------------------------------------------------------

    @app.post("/api/books/upload", response_model=BookDetailResponse)
    async def upload_book(
        file: UploadFile = File(...),
        title: str | None = Form(default=None),
    ) -> BookDetailResponse:
        filename = file.filename or "uploaded_book"
        ext = Path(filename).suffix.lower()
        if ext not in (".epub", ".pdf"):
            raise HTTPException(status_code=400, detail="Only .epub and .pdf files are supported")

        book_id = uuid4().hex[:12]
        book_file_dir = files_root / book_id
        book_file_dir.mkdir(parents=True, exist_ok=True)
        dest_file = book_file_dir / _safe_filename(filename)

        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        dest_file.write_bytes(content)

        book_assets_dir = assets_root / book_id
        book_assets_dir.mkdir(parents=True, exist_ok=True)

        try:
            if ext == ".epub":
                parsed = parse_epub(dest_file, book_id=book_id, assets_dir=book_assets_dir)
                book_format = "epub"
            else:
                parsed = parse_pdf(dest_file, book_id=book_id, assets_dir=book_assets_dir)
                book_format = "pdf"
        except Exception as exc:
            shutil.rmtree(book_file_dir, ignore_errors=True)
            shutil.rmtree(book_assets_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=f"Failed to parse {ext} file: {exc}") from exc

        final_title = (title or "").strip() or parsed.title or Path(filename).stem
        book_meta = store.create_book(
            book_id=book_id,
            title=final_title,
            author=parsed.author,
            book_format=book_format,
            file_path=str(dest_file),
            assets_dir=str(book_assets_dir),
            chapters=parsed.chapters,
            blocks=parsed.blocks,
        )
        return BookDetailResponse(book=book_meta, chapters=store.get_chapters(book_id))

    @app.get("/api/books", response_model=list[BookMeta])
    async def list_books() -> list[BookMeta]:
        return store.list_books()

    @app.get("/api/books/{book_id}", response_model=BookDetailResponse)
    async def get_book_detail(book_id: str) -> BookDetailResponse:
        book = _require_book(book_id)
        chapters = store.get_chapters(book_id)
        return BookDetailResponse(book=book, chapters=chapters)

    @app.delete("/api/books/{book_id}")
    async def delete_book(book_id: str) -> dict[str, Any]:
        _require_book(book_id)
        task = batch_tasks.pop(book_id, None)
        if task and not task.done():
            task.cancel()
        store.delete_book(book_id)
        shutil.rmtree(files_root / book_id, ignore_errors=True)
        shutil.rmtree(assets_root / book_id, ignore_errors=True)
        return {"deleted": True, "book_id": book_id}

    @app.get("/api/books/{book_id}/chapters/{idx}", response_model=ChapterContentResponse)
    async def get_chapter(book_id: str, idx: int) -> ChapterContentResponse:
        book = _require_book(book_id)
        chapters = store.get_chapters(book_id)
        chapter = next((c for c in chapters if c.index == idx), None)
        if chapter is None:
            raise HTTPException(status_code=404, detail=f"Chapter {idx} not found")
        blocks = store.get_chapter_blocks(book_id, idx)
        return ChapterContentResponse(
            book=book,
            chapter=chapter,
            chapters=chapters,
            blocks=blocks,
        )

    @app.get("/api/books/{book_id}/assets/{asset_path:path}")
    async def get_book_asset(book_id: str, asset_path: str) -> FileResponse:
        book = _require_book(book_id)
        assets_dir = Path(book.assets_dir or (assets_root / book_id)).resolve()
        target = (assets_dir / asset_path).resolve()
        try:
            target.relative_to(assets_dir)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Invalid asset path") from exc
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Asset not found")
        return FileResponse(str(target))

    # ------------------------------------------------------------------
    # Interactive Translation, Editing & Explanation
    # ------------------------------------------------------------------

    @app.post("/api/books/{book_id}/translate-blocks")
    async def translate_blocks(book_id: str, req: TranslateBlocksRequest) -> dict[str, Any]:
        _require_book(book_id)
        requested = store.get_blocks_by_ids(book_id, req.block_ids)
        if not requested:
            raise HTTPException(status_code=404, detail="No matching blocks found")

        chapter_cache: dict[int, list[BookBlock]] = {}
        for blk in requested:
            if blk.chapter_index not in chapter_cache:
                chapter_cache[blk.chapter_index] = store.get_chapter_blocks(book_id, blk.chapter_index)

        use_two_pass = req.two_pass if req.two_pass is not None else active_engine.config.two_pass
        can_chunk_two_pass = (
            len(requested) > 1
            and use_two_pass
            and active_engine.config.provider == ProviderType.OLLAMA
            and not req.model_override
            and active_engine.config.draft_model != active_engine.config.primary_model
        )

        updated_blocks: list[BookBlock] = []
        if can_chunk_two_pass:
            ctx_win = active_engine.config.context_window
            chunk_reqs: list[TranslationRequest] = []
            req_meta: list[tuple[BookBlock, list[BookBlock], int]] = []
            for blk in requested:
                ch_blocks = chapter_cache[blk.chapter_index]
                pos = next((i for i, b in enumerate(ch_blocks) if b.id == blk.id), 0)
                if not blk.translatable or not blk.source_text.strip():
                    updated_blocks.append(blk)
                    continue
                ctx_before, ctx_after = _neighbor_context(ch_blocks, pos, ctx_win)
                chunk_reqs.append(
                    TranslationRequest(
                        text=blk.source_text,
                        project_id=book_id,
                        domain="book",
                        context_before=ctx_before,
                        context_after=ctx_after,
                        register=req.register,
                        genre_profile=req.genre_profile,
                        two_pass=req.two_pass,
                        force_refresh=req.force_refresh,
                        model_override=req.model_override,
                    )
                )
                req_meta.append((blk, ch_blocks, pos))

            if chunk_reqs:
                results = await active_engine.translate_two_pass_chunk(chunk_reqs)
                for (blk, ch_blocks, pos), res in zip(req_meta, results):
                    updated = store.update_block_translation(
                        book_id=book_id,
                        block_id=blk.id,
                        translated_text=res.translated_text,
                        model_used=res.model_used,
                        register_used=res.detected_register.value,
                        is_edited=False,
                    )
                    final_blk = updated or blk
                    ch_blocks[pos] = final_blk
                    updated_blocks.append(final_blk)
        else:
            for blk in requested:
                ch_blocks = chapter_cache[blk.chapter_index]
                pos = next((i for i, b in enumerate(ch_blocks) if b.id == blk.id), 0)
                updated = await _translate_single_block(
                    book_id=book_id,
                    block=blk,
                    chapter_blocks=ch_blocks,
                    chapter_pos=pos,
                    register=req.register,
                    two_pass=req.two_pass,
                    force_refresh=req.force_refresh,
                    model_override=req.model_override,
                    genre_profile=req.genre_profile,
                )
                ch_blocks[pos] = updated
                updated_blocks.append(updated)

        return {
            "book": store.get_book(book_id),
            "blocks": [b.model_dump() for b in updated_blocks],
        }

    @app.post("/api/books/{book_id}/blocks/{block_id}/explain", response_model=ExplainBlockResponse)
    async def explain_block(
        book_id: str,
        block_id: str,
        _req: ExplainBlockRequest | None = Body(default=None),
    ) -> ExplainBlockResponse:
        _require_book(book_id)
        block = store.get_block(book_id, block_id)
        if block is None:
            raise HTTPException(status_code=404, detail=f"Block '{block_id}' not found")
        ch_blocks = store.get_chapter_blocks(book_id, block.chapter_index)
        pos = next((i for i, b in enumerate(ch_blocks) if b.id == block.id), 0)
        ctx_before, _ = _neighbor_context(ch_blocks, pos, active_engine.config.context_window)
        explanation = await active_engine.explain_line(
            text=block.source_text,
            context_before=ctx_before,
            project_id=book_id,
        )
        return ExplainBlockResponse(block_id=block_id, explanation=explanation)

    @app.put("/api/books/{book_id}/blocks/{block_id}")
    async def update_block(
        book_id: str,
        block_id: str,
        req: UpdateBlockRequest,
    ) -> dict[str, Any]:
        _require_book(book_id)
        existing = store.get_block(book_id, block_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Block '{block_id}' not found")

        ch_blocks = store.get_chapter_blocks(book_id, existing.chapter_index)
        pos = next((i for i, b in enumerate(ch_blocks) if b.id == existing.id), 0)
        ctx_before, _ = _neighbor_context(ch_blocks, pos, active_engine.config.context_window)

        resolved_reg = _resolve_register(
            req.register or existing.register_used,
            active_engine.config.register,
        )

        updated = store.update_block_translation(
            book_id=book_id,
            block_id=block_id,
            translated_text=req.translated_text,
            register_used=resolved_reg.value,
            is_edited=True,
        )
        golden_id = active_engine.record_user_edit(
            source_text=existing.source_text,
            edited_translation=req.translated_text,
            project_id=book_id,
            domain="book",
            register=resolved_reg,
            original_translation=existing.translated_text,
            context_before=ctx_before,
        )
        return {
            "block": updated.model_dump() if updated else None,
            "golden_pair_id": golden_id,
            "book": store.get_book(book_id),
        }

    # ------------------------------------------------------------------
    # Full-book Batch Translation + SSE Progress
    # ------------------------------------------------------------------

    @app.post("/api/books/{book_id}/batch/start")
    async def start_batch(
        book_id: str,
        req: BatchStartRequest | None = Body(default=None),
    ) -> dict[str, Any]:
        _require_book(book_id)
        params = req or BatchStartRequest()

        existing_task = batch_tasks.get(book_id)
        if existing_task and not existing_task.done():
            raise HTTPException(status_code=409, detail="Batch translation already running for this book")

        all_blocks = store.get_all_blocks(book_id)
        chapter_filter = set(params.chapter_indices) if params.chapter_indices else None

        targets = [
            b
            for b in all_blocks
            if b.translatable
            and b.source_text.strip()
            and (chapter_filter is None or b.chapter_index in chapter_filter)
            and (params.force_refresh or not b.translated_text.strip())
        ]

        if not targets:
            store.update_batch_state(book_id, status="completed", total=0, completed=0, error="")
            book = store.get_book(book_id)
            _broadcast_event(
                book_id,
                "completed",
                {"book_id": book_id, "status": "completed", "total": 0, "completed": 0},
            )
            return {"status": "completed", "total": 0, "book": book}

        store.update_batch_state(book_id, status="running", total=len(targets), completed=0, error="")
        _broadcast_event(
            book_id,
            "started",
            {"book_id": book_id, "status": "running", "total": len(targets), "completed": 0},
        )

        # Group chapter blocks once for context lookup
        by_chapter: dict[int, list[BookBlock]] = {}
        for blk in all_blocks:
            by_chapter.setdefault(blk.chapter_index, []).append(blk)

        async def _runner() -> None:
            completed = 0
            use_two_pass = (
                params.two_pass if params.two_pass is not None else active_engine.config.two_pass
            )
            use_chunked_two_pass = (
                use_two_pass
                and active_engine.config.provider == ProviderType.OLLAMA
                and not params.model_override
                and active_engine.config.draft_model != active_engine.config.primary_model
            )
            try:
                if use_chunked_two_pass and len(targets) > 1:
                    ctx_win = active_engine.config.context_window
                    chunk_size = 8
                    for start in range(0, len(targets), chunk_size):
                        slice_blks = targets[start : start + chunk_size]
                        chunk_reqs: list[TranslationRequest] = []
                        meta_list: list[tuple[BookBlock, list[BookBlock], int]] = []
                        for blk in slice_blks:
                            ch_blocks = by_chapter.get(blk.chapter_index, [])
                            pos = next((i for i, b in enumerate(ch_blocks) if b.id == blk.id), 0)
                            ctx_before, ctx_after = _neighbor_context(ch_blocks, pos, ctx_win)
                            chunk_reqs.append(
                                TranslationRequest(
                                    text=blk.source_text,
                                    project_id=book_id,
                                    domain="book",
                                    context_before=ctx_before,
                                    context_after=ctx_after,
                                    register=params.register,
                                    genre_profile=params.genre_profile,
                                    two_pass=params.two_pass,
                                    force_refresh=params.force_refresh,
                                    model_override=params.model_override,
                                )
                            )
                            meta_list.append((blk, ch_blocks, pos))

                        async def _on_chunk_item(idx: int, res: Any) -> None:
                            nonlocal completed
                            blk, ch_blocks, pos = meta_list[idx]
                            updated = store.update_block_translation(
                                book_id=book_id,
                                block_id=blk.id,
                                translated_text=res.translated_text,
                                model_used=res.model_used,
                                register_used=res.detected_register.value,
                                is_edited=False,
                            )
                            final_blk = updated or blk
                            if pos < len(ch_blocks):
                                ch_blocks[pos] = final_blk
                            completed += 1
                            store.update_batch_state(book_id, status="running", completed=completed)
                            _broadcast_event(
                                book_id,
                                "progress",
                                {
                                    "book_id": book_id,
                                    "status": "running",
                                    "total": len(targets),
                                    "completed": completed,
                                    "block": final_blk.model_dump(),
                                },
                            )

                        await active_engine.translate_two_pass_chunk(
                            chunk_reqs, on_progress=_on_chunk_item
                        )
                else:
                    for blk in targets:
                        ch_blocks = by_chapter.get(blk.chapter_index, [])
                        pos = next((i for i, b in enumerate(ch_blocks) if b.id == blk.id), 0)
                        updated = await _translate_single_block(
                            book_id=book_id,
                            block=blk,
                            chapter_blocks=ch_blocks,
                            chapter_pos=pos,
                            register=params.register,
                            two_pass=params.two_pass,
                            force_refresh=params.force_refresh,
                            model_override=params.model_override,
                            genre_profile=params.genre_profile,
                        )
                        if pos < len(ch_blocks):
                            ch_blocks[pos] = updated
                        completed += 1
                        store.update_batch_state(book_id, status="running", completed=completed)
                        _broadcast_event(
                            book_id,
                            "progress",
                            {
                                "book_id": book_id,
                                "status": "running",
                                "total": len(targets),
                                "completed": completed,
                                "block": updated.model_dump(),
                            },
                        )
                store.update_batch_state(book_id, status="completed", completed=completed, error="")
                _broadcast_event(
                    book_id,
                    "completed",
                    {
                        "book_id": book_id,
                        "status": "completed",
                        "total": len(targets),
                        "completed": completed,
                    },
                )
            except asyncio.CancelledError:
                store.update_batch_state(book_id, status="stopped", completed=completed)
                _broadcast_event(
                    book_id,
                    "stopped",
                    {
                        "book_id": book_id,
                        "status": "stopped",
                        "total": len(targets),
                        "completed": completed,
                    },
                )
                raise
            except Exception as exc:
                store.update_batch_state(book_id, status="error", completed=completed, error=str(exc))
                _broadcast_event(
                    book_id,
                    "error",
                    {
                        "book_id": book_id,
                        "status": "error",
                        "total": len(targets),
                        "completed": completed,
                        "error": str(exc),
                    },
                )

        batch_tasks[book_id] = asyncio.create_task(_runner())
        return {"status": "running", "total": len(targets), "book": store.get_book(book_id)}

    @app.post("/api/books/{book_id}/batch/stop")
    async def stop_batch(book_id: str) -> dict[str, Any]:
        _require_book(book_id)
        task = batch_tasks.get(book_id)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        else:
            store.update_batch_state(book_id, status="stopped")
            _broadcast_event(book_id, "stopped", {"book_id": book_id, "status": "stopped"})
        return {"status": "stopped", "book": store.get_book(book_id)}

    @app.get("/api/books/{book_id}/batch/events")
    async def batch_events(book_id: str) -> StreamingResponse:
        book = _require_book(book_id)
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        batch_subscribers.setdefault(book_id, set()).add(queue)

        async def _stream() -> AsyncIterator[str]:
            try:
                snapshot = {
                    "book_id": book_id,
                    "status": book.batch_status,
                    "total": book.batch_total,
                    "completed": book.batch_completed,
                    "error": book.batch_error,
                    "translated_count": book.translated_count,
                    "translatable_count": book.translatable_count,
                }
                yield f"event: snapshot\ndata: {json.dumps(snapshot, ensure_ascii=False)}\n\n"
                while True:
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"event: {item['event']}\ndata: {json.dumps(item['data'], ensure_ascii=False)}\n\n"
                        if item["event"] in ("completed", "stopped", "error"):
                            break
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        current = store.get_book(book_id)
                        if current is None or current.batch_status != "running":
                            break
            finally:
                subs = batch_subscribers.get(book_id)
                if subs:
                    subs.discard(queue)

        return StreamingResponse(_stream(), media_type="text/event-stream")

    # ------------------------------------------------------------------
    # Glossary
    # ------------------------------------------------------------------

    @app.get("/api/books/{book_id}/glossary", response_model=GlossaryListResponse)
    async def get_glossary(book_id: str) -> GlossaryListResponse:
        _require_book(book_id)
        entries = active_engine.get_glossary(book_id)
        return GlossaryListResponse(book_id=book_id, entries=entries)

    @app.post("/api/books/{book_id}/glossary", response_model=GlossaryListResponse)
    async def upsert_glossary(book_id: str, req: GlossaryCreateRequest) -> GlossaryListResponse:
        _require_book(book_id)
        entry = GlossaryEntry(
            source_term=req.source_term.strip(),
            target_term=req.target_term.strip(),
            note=req.note.strip(),
            project_id=book_id,
        )
        active_engine.upsert_glossary_entry(entry)
        return GlossaryListResponse(book_id=book_id, entries=active_engine.get_glossary(book_id))

    @app.delete("/api/books/{book_id}/glossary", response_model=GlossaryListResponse)
    async def delete_glossary_query(
        book_id: str,
        source_term: str = Query(..., min_length=1),
    ) -> GlossaryListResponse:
        _require_book(book_id)
        active_engine.delete_glossary_entry(book_id, source_term)
        return GlossaryListResponse(book_id=book_id, entries=active_engine.get_glossary(book_id))

    @app.delete("/api/books/{book_id}/glossary/{source_term:path}", response_model=GlossaryListResponse)
    async def delete_glossary_path(book_id: str, source_term: str) -> GlossaryListResponse:
        _require_book(book_id)
        active_engine.delete_glossary_entry(book_id, source_term)
        return GlossaryListResponse(book_id=book_id, entries=active_engine.get_glossary(book_id))

    @app.post("/api/books/{book_id}/glossary/suggest", response_model=GlossaryListResponse)
    async def suggest_glossary(
        book_id: str,
        req: GlossarySuggestRequest | None = Body(default=None),
    ) -> GlossaryListResponse:
        _require_book(book_id)
        params = req or GlossarySuggestRequest()
        raw_text = (params.text or "").strip()
        if raw_text:
            suggestions = await active_engine.extract_glossary_suggestions(
                raw_text,
                project_id=book_id,
            )
            return GlossaryListResponse(book_id=book_id, entries=suggestions)

        if params.scope == "chapter" and params.chapter_index is not None:
            blocks = store.get_chapter_blocks(book_id, params.chapter_index)
        else:
            blocks = store.get_all_blocks(book_id)

        blocks_text = [
            b.source_text.strip()
            for b in blocks
            if b.translatable and b.source_text.strip()
        ]
        if not blocks_text:
            return GlossaryListResponse(book_id=book_id, entries=[])

        sample_text = "\n".join(blocks_text[:30])[:4500]
        suggestions = await active_engine.extract_glossary_suggestions(
            sample_text,
            project_id=book_id,
            blocks_text=blocks_text,
        )
        return GlossaryListResponse(book_id=book_id, entries=suggestions)

    # ------------------------------------------------------------------
    # Export (EPUB / PDF / HTML)
    # ------------------------------------------------------------------

    @app.get("/api/books/{book_id}/export")
    async def export_book(
        book_id: str,
        format: Literal["epub", "pdf", "html"] = Query(default="html"),
        mode: Literal["bilingual", "persian"] = Query(default="bilingual"),
    ) -> FileResponse:
        book = _require_book(book_id)
        chapters = store.get_chapters(book_id)
        all_blocks = store.get_all_blocks(book_id)
        by_ch: dict[int, list[BookBlock]] = {}
        for b in all_blocks:
            by_ch.setdefault(b.chapter_index, []).append(b)
        chapters_with_blocks: list[tuple[ChapterMeta, list[BookBlock]]] = [
            (ch, by_ch.get(ch.index, [])) for ch in chapters
        ]

        safe_stem = _safe_filename(book.title)
        out_dir = exports_root / book_id
        out_dir.mkdir(parents=True, exist_ok=True)
        assets_dir = Path(book.assets_dir or (assets_root / book_id))

        if format == "epub":
            if book.format != "epub":
                raise HTTPException(
                    status_code=400,
                    detail="EPUB export is only available for EPUB source books; use pdf or html format.",
                )
            out_file = out_dir / f"{safe_stem}_{mode}.epub"
            export_epub(book.file_path, chapters_with_blocks, out_file, mode=mode)
            return FileResponse(
                str(out_file),
                media_type="application/epub+zip",
                filename=out_file.name,
            )

        if format == "html":
            out_file = out_dir / f"{safe_stem}_{mode}.html"
            export_html(book, chapters_with_blocks, assets_dir, out_file, mode=mode)
            return FileResponse(
                str(out_file),
                media_type="text/html; charset=utf-8",
                filename=out_file.name,
            )

        # format == "pdf"
        out_pdf = out_dir / f"{safe_stem}_{mode}.pdf"
        result_path, actual_fmt = export_pdf(book, chapters_with_blocks, assets_dir, out_pdf, mode=mode)
        if actual_fmt == "pdf":
            return FileResponse(
                str(result_path),
                media_type="application/pdf",
                filename=result_path.name,
            )
        return FileResponse(
            str(result_path),
            media_type="text/html; charset=utf-8",
            filename=result_path.name,
            headers={"X-Export-Fallback": "html"},
        )

    # ------------------------------------------------------------------
    # Frontend Static Assets + SPA Fallback
    # ------------------------------------------------------------------

    if resolved_dist.is_dir() and (resolved_dist / "index.html").is_file():
        assets_sub = resolved_dist / "assets"
        if assets_sub.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_sub)), name="frontend-assets")

        index_html_path = resolved_dist / "index.html"

        @app.get("/", include_in_schema=False)
        async def serve_spa_root() -> HTMLResponse:
            return HTMLResponse(index_html_path.read_text(encoding="utf-8"))

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa_fallback(full_path: str) -> Any:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found")
            candidate = (resolved_dist / full_path).resolve()
            try:
                candidate.relative_to(resolved_dist.resolve())
            except ValueError:
                candidate = index_html_path
            if candidate.is_file():
                return FileResponse(str(candidate))
            return HTMLResponse(index_html_path.read_text(encoding="utf-8"))

    return app


app = create_app()
