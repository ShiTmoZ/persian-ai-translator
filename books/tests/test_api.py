"""Integration tests for books FastAPI endpoints, mocked translation, golden edits, batch SSE, and export."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from books.backend.api import create_app
from books.backend.models import BlockType, BookBlock, ChapterMeta
from books.tests.test_epub import create_sample_epub
from books.tests.test_pdf import create_two_column_pdf
from translator_core import (
    GenreProfile,
    GlossaryEntry,
    LineExplanation,
    ProviderType,
    Register,
    TranslationConfig,
    TranslationEngine,
    TranslationRequest,
    TranslationResult,
)


def _build_test_client(tmp_path: Path):
    data_dir = tmp_path / "data"
    cfg = TranslationConfig(
        db_path=str(data_dir / "translate.db"),
        primary_model="qwen2.5:14b",
        register=Register.LITERARY,
    )
    engine = TranslationEngine(cfg)

    async def fake_translate(req: TranslationRequest) -> TranslationResult:
        reg = req.register if req.register and req.register != Register.AUTO else Register.LITERARY
        return TranslationResult(
            source_text=req.text,
            translated_text=f"ترجمه ({reg.value}): {req.text}",
            detected_register=reg,
            model_used="mock-qwen",
            provider_used=ProviderType.OLLAMA,
        )

    async def fake_explain(text: str, context_before=None, project_id="default") -> LineExplanation:
        return LineExplanation(
            source_text=text,
            natural_translation="ترجمه طبیعی نمونه",
            literal_translation="ترجمه تحت‌اللفظی نمونه",
            register_note="Literary tone",
            idioms_and_slang=[{"expression": "harbor", "meaning": "port", "persian_equivalent": "بندرگاه"}],
            model_used="mock-qwen",
        )

    engine.translate = AsyncMock(side_effect=fake_translate)  # type: ignore[method-assign]
    engine.explain_line = AsyncMock(side_effect=fake_explain)  # type: ignore[method-assign]
    engine.list_ollama_models = AsyncMock(return_value=["qwen2.5:14b", "aya-expanse:8b"])  # type: ignore[method-assign]
    engine.health_check = AsyncMock(return_value={"ollama": True, "models": ["qwen2.5:14b"]})  # type: ignore[method-assign]
    engine.extract_glossary_suggestions = AsyncMock(  # type: ignore[method-assign]
        return_value=[]
    )

    app = create_app(
        books_db_path=data_dir / "books.db",
        data_dir=data_dir,
        config_path=data_dir / "config.json",
        engine=engine,
        frontend_dist=tmp_path / "no_dist",
    )
    return TestClient(app), data_dir, engine


def test_upload_translate_edit_golden_pairs_and_export(tmp_path: Path) -> None:
    client, data_dir, _engine = _build_test_client(tmp_path)
    epub_path = create_sample_epub(tmp_path / "novel.epub")

    with client:
        # Health & Models
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        m = client.get("/api/models")
        assert m.status_code == 200
        assert "qwen2.5:14b" in m.json()["models"]

        # Upload EPUB
        with epub_path.open("rb") as f:
            up = client.post(
                "/api/books/upload",
                files={"file": ("novel.epub", f, "application/epub+zip")},
            )
        assert up.status_code == 200
        book_id = up.json()["book"]["id"]
        assert up.json()["book"]["chapter_count"] == 2

        # List books
        listed = client.get("/api/books")
        assert listed.status_code == 200
        assert len(listed.json()) == 1

        # Fetch Chapter 0 & Asset
        ch0 = client.get(f"/api/books/{book_id}/chapters/0")
        assert ch0.status_code == 200
        blocks = ch0.json()["blocks"]
        para = next(b for b in blocks if b["block_type"] == "paragraph")
        img = next(b for b in blocks if b["block_type"] == "image")

        asset_resp = client.get(f"/api/books/{book_id}/assets/{img['asset_path']}")
        assert asset_resp.status_code == 200
        assert len(asset_resp.content) > 0

        # Translate single paragraph
        tr = client.post(
            f"/api/books/{book_id}/translate-blocks",
            json={"block_ids": [para["id"]], "register": "literary"},
        )
        assert tr.status_code == 200
        translated_para = tr.json()["blocks"][0]
        assert translated_para["translated_text"].startswith("ترجمه (literary):")

        # Explain block
        exp = client.post(f"/api/books/{book_id}/blocks/{para['id']}/explain")
        assert exp.status_code == 200
        assert exp.json()["explanation"]["natural_translation"] == "ترجمه طبیعی نمونه"

        # User manual edit -> updates books.db AND golden_pairs in translate.db
        edited_fa = "مه صبحگاهی به آرامی بر فراز بندرگاه پخش شد."
        ed = client.put(
            f"/api/books/{book_id}/blocks/{para['id']}",
            json={"translated_text": edited_fa, "register": "literary"},
        )
        assert ed.status_code == 200
        assert ed.json()["block"]["is_edited"] is True
        assert ed.json()["block"]["translated_text"] == edited_fa
        assert ed.json()["golden_pair_id"] > 0

        conn = sqlite3.connect(str(data_dir / "translate.db"))
        row = conn.execute(
            "SELECT source_text, original_translation, edited_translation, project_id, domain FROM golden_pairs WHERE id = ?",
            (ed.json()["golden_pair_id"],),
        ).fetchone()
        conn.close()
        assert row is not None
        assert row[0] == para["source_text"]
        assert row[2] == edited_fa
        assert row[3] == book_id
        assert row[4] == "book"

        # Glossary CRUD
        g_post = client.post(
            f"/api/books/{book_id}/glossary",
            json={"source_term": "harbor", "target_term": "بندرگاه", "note": "nautical"},
        )
        assert g_post.status_code == 200
        assert len(g_post.json()["entries"]) == 1

        g_del = client.delete(f"/api/books/{book_id}/glossary", params={"source_term": "harbor"})
        assert g_del.status_code == 200
        assert g_del.json()["entries"] == []

        # Export EPUB & HTML
        ex_epub = client.get(f"/api/books/{book_id}/export", params={"format": "epub", "mode": "bilingual"})
        assert ex_epub.status_code == 200
        assert len(ex_epub.content) > 100

        ex_html = client.get(f"/api/books/{book_id}/export", params={"format": "html", "mode": "persian"})
        assert ex_html.status_code == 200
        assert 'dir="rtl"' in ex_html.text


def test_batch_translation_and_pdf_upload(tmp_path: Path) -> None:
    client, _data_dir, _engine = _build_test_client(tmp_path)
    pdf_path = create_two_column_pdf(tmp_path / "paper.pdf")

    with client:
        with pdf_path.open("rb") as f:
            up = client.post(
                "/api/books/upload",
                files={"file": ("paper.pdf", f, "application/pdf")},
            )
        assert up.status_code == 200
        book_id = up.json()["book"]["id"]

        # Start batch translation
        start = client.post(f"/api/books/{book_id}/batch/start", json={})
        assert start.status_code == 200
        assert start.json()["total"] > 0

        # Wait briefly for async batch task to complete
        for _ in range(30):
            detail = client.get(f"/api/books/{book_id}").json()["book"]
            if detail["batch_status"] == "completed":
                break
            time.sleep(0.05)
        assert detail["batch_status"] == "completed"
        assert detail["translated_count"] == detail["translatable_count"]

        # Verify SSE snapshot event on batch/events
        with client.stream("GET", f"/api/books/{book_id}/batch/events") as sse:
            assert sse.status_code == 200
            lines = []
            for raw_line in sse.iter_lines():
                if raw_line:
                    lines.append(raw_line)
                if len(lines) >= 2:
                    break
            assert any("event: snapshot" in ln for ln in lines)
            data_line = next(ln for ln in lines if ln.startswith("data:"))
            snap = json.loads(data_line.removeprefix("data:").strip())
            assert snap["book_id"] == book_id

        # Settings roundtrip
        s_get = client.get("/api/settings").json()
        s_get["two_pass"] = True
        s_put = client.put("/api/settings", json=s_get)
        assert s_put.status_code == 200
        assert s_put.json()["two_pass"] is True

        # EPUB export on PDF book rejects cleanly with 400
        bad_exp = client.get(f"/api/books/{book_id}/export", params={"format": "epub"})
        assert bad_exp.status_code == 400

        # Delete book cleans up DB & files
        deleted = client.delete(f"/api/books/{book_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True
        assert client.get(f"/api/books/{book_id}").status_code == 404


def test_glossary_suggest_whole_book_scope_and_genre_profile(tmp_path: Path) -> None:
    client, _data_dir, engine = _build_test_client(tmp_path)
    app = client.app
    store = app.state.store

    # Build a multi-chapter book exceeding 4500 chars total to verify no 4500-char truncation on blocks_text
    ch0_blocks = [
        BookBlock(
            id=f"bk1_c0_b{i}",
            book_id="bk1",
            chapter_index=0,
            order_index=i,
            block_type=BlockType.PARAGRAPH,
            source_text=f"Chapter zero paragraph {i} mentioning Winston and Big Brother. " + ("x" * 180),
            translatable=True,
        )
        for i in range(30)
    ]
    ch1_blocks = [
        BookBlock(
            id="bk1_c1_b0",
            book_id="bk1",
            chapter_index=1,
            order_index=0,
            block_type=BlockType.PARAGRAPH,
            source_text="Chapter one introduces O'Brien and the Ministry of Love.",
            translatable=True,
        ),
    ]
    store.create_book(
        book_id="bk1",
        title="Big Book",
        author="Author",
        book_format="pdf",
        file_path="dummy.pdf",
        assets_dir=str(tmp_path),
        chapters=[
            ChapterMeta(book_id="bk1", index=0, title="Ch 0"),
            ChapterMeta(book_id="bk1", index=1, title="Ch 1"),
        ],
        blocks=ch0_blocks + ch1_blocks,
    )

    recorded_calls: list[dict] = []

    async def fake_suggest(text: str, project_id: str, blocks_text=None):
        recorded_calls.append(
            {"text": text, "project_id": project_id, "blocks_text": blocks_text}
        )
        return [
            GlossaryEntry(
                source_term="Ministry of Love",
                target_term="وزارت عشق",
                note="organization",
                project_id=project_id,
            )
        ]

    engine.extract_glossary_suggestions = AsyncMock(side_effect=fake_suggest)  # type: ignore[method-assign]

    with client:
        # /api/models exposes analysis_model
        m = client.get("/api/models")
        assert m.status_code == 200
        assert "analysis_model" in m.json()

        # Default scope="book" passes ALL 31 translatable blocks across both chapters
        resp_book = client.post("/api/books/bk1/glossary/suggest", json={"chapter_index": 0})
        assert resp_book.status_code == 200
        assert len(resp_book.json()["entries"]) == 1
        assert len(recorded_calls) == 1
        assert recorded_calls[0]["blocks_text"] is not None
        assert len(recorded_calls[0]["blocks_text"]) == 31
        assert any("Ministry of Love" in blk for blk in recorded_calls[0]["blocks_text"])

        # scope="chapter" passes only chapter 1's blocks
        resp_ch = client.post(
            "/api/books/bk1/glossary/suggest",
            json={"scope": "chapter", "chapter_index": 1},
        )
        assert resp_ch.status_code == 200
        assert len(recorded_calls) == 2
        assert len(recorded_calls[1]["blocks_text"]) == 1
        assert "Ministry of Love" in recorded_calls[1]["blocks_text"][0]

        # translate-blocks forwards genre_profile into TranslationRequest
        tr = client.post(
            "/api/books/bk1/translate-blocks",
            json={
                "block_ids": ["bk1_c1_b0"],
                "genre_profile": GenreProfile.LITERARY_NOVEL.value,
            },
        )
        assert tr.status_code == 200
        last_req = engine.translate.call_args.args[0]
        assert last_req.genre_profile == GenreProfile.LITERARY_NOVEL
