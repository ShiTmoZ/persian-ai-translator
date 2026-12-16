"""Tests for layout-aware PDF parsing (1-col vs 2-col, code/math/header-footer/image) and PDF/HTML export."""

from __future__ import annotations

import base64
from pathlib import Path

import fitz

from books.backend.models import BlockType, BookBlock, BookMeta, ChapterMeta
from books.backend.pdf_exporter import export_html, export_pdf, generate_export_html
from books.backend.pdf_parser import _join_prose_lines, parse_pdf

_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ZkAAAAASUVORK5CYII="
)


def create_two_column_pdf(dest: Path) -> Path:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)

    # Header near top
    page.insert_text((260, 28), "Journal Header - 1", fontname="helv", fontsize=9)

    # Full-width Title (spans across mid_x = 306)
    page.insert_text(
        (90, 75),
        "A Comprehensive Study of Two-Column Layouts and Algorithms",
        fontname="hebo",
        fontsize=17,
    )

    # Left column blocks (x0=50..275)
    page.insert_textbox(
        fitz.Rect(50, 130, 275, 220),
        "Left column first paragraph explains how text flows vertically before jumping right.",
        fontname="helv",
        fontsize=11,
    )
    page.insert_textbox(
        fitz.Rect(50, 240, 275, 330),
        "Left column second paragraph continues the narrative smoothly across lines.",
        fontname="helv",
        fontsize=11,
    )
    # Code block in left column using Courier (monospace)
    page.insert_textbox(
        fitz.Rect(50, 350, 275, 430),
        "def compute(x):\n    return x * 2",
        fontname="cour",
        fontsize=10,
    )

    # Right column blocks (x0=330..560)
    page.insert_textbox(
        fitz.Rect(330, 130, 560, 220),
        "Right column first paragraph should appear after all left column blocks.",
        fontname="helv",
        fontsize=11,
    )
    # Math block in right column
    page.insert_textbox(
        fitz.Rect(330, 240, 560, 300),
        "∑ α_i × β_i = ∫ f(x) dx  (1)",
        fontname="helv",
        fontsize=11,
    )

    # Embed a small image in right column
    page.insert_image(fitz.Rect(350, 330, 430, 410), stream=_TINY_PNG)

    # Footer near bottom
    page.insert_text((290, 770), "Page 1", fontname="helv", fontsize=9)

    doc.set_metadata({"title": "Two Column Paper", "author": "Dr. Layout"})
    doc.save(str(dest))
    doc.close()
    return dest


def test_parse_pdf_two_column_reading_order_and_classification(tmp_path: Path) -> None:
    pdf_path = create_two_column_pdf(tmp_path / "twocol.pdf")
    assets_dir = tmp_path / "pdf_assets"

    parsed = parse_pdf(pdf_path, book_id="pdf1", assets_dir=assets_dir)

    assert parsed.title == "Two Column Paper"
    assert parsed.author == "Dr. Layout"
    assert len(parsed.chapters) == 1

    blocks = parsed.blocks
    content_blocks = [b for b in blocks if b.block_type != BlockType.HEADER_FOOTER]
    hf_blocks = [b for b in blocks if b.block_type == BlockType.HEADER_FOOTER]

    assert len(hf_blocks) >= 1
    assert all(not b.translatable for b in hf_blocks)

    # Heading should come first (full-width span above columns)
    assert content_blocks[0].block_type == BlockType.HEADING
    assert "Comprehensive Study" in content_blocks[0].source_text

    # Reading order: Left column paragraphs + code MUST precede Right column paragraph
    texts = [b.source_text for b in content_blocks]
    idx_left1 = next(i for i, t in enumerate(texts) if "Left column first" in t)
    idx_left2 = next(i for i, t in enumerate(texts) if "Left column second" in t)
    idx_code = next(i for i, t in enumerate(texts) if "def compute" in t)
    idx_right1 = next(i for i, t in enumerate(texts) if "Right column first" in t)
    assert idx_left1 < idx_left2 < idx_code < idx_right1

    # Classification checks
    code_blk = content_blocks[idx_code]
    assert code_blk.block_type == BlockType.CODE
    assert code_blk.translatable is False

    math_blks = [b for b in content_blocks if b.block_type == BlockType.MATH]
    assert len(math_blks) >= 1
    assert math_blks[0].translatable is False

    img_blks = [b for b in content_blocks if b.block_type == BlockType.IMAGE]
    assert len(img_blks) == 1
    assert img_blks[0].translatable is False
    assert (assets_dir / img_blks[0].asset_path).is_file()


def test_export_html_and_pdf_fallback(tmp_path: Path) -> None:
    pdf_path = create_two_column_pdf(tmp_path / "twocol.pdf")
    assets_dir = tmp_path / "pdf_assets"
    parsed = parse_pdf(pdf_path, book_id="pdf1", assets_dir=assets_dir)

    for b in parsed.blocks:
        if b.translatable:
            b.translated_text = "متن آزمایشی فارسی"

    from books.backend.models import BookMeta

    meta = BookMeta(
        id="pdf1",
        title=parsed.title,
        author=parsed.author,
        format="pdf",
        file_path=str(pdf_path),
        assets_dir=str(assets_dir),
    )
    chapters_with_blocks = [(parsed.chapters[0], parsed.blocks)]

    html_out = export_html(
        meta, chapters_with_blocks, assets_dir, tmp_path / "out.html", mode="bilingual"
    )
    html_text = html_out.read_text(encoding="utf-8")
    assert 'dir="rtl"' in html_text
    assert "Vazirmatn" in html_text
    assert "متن آزمایشی فارسی" in html_text
    assert "def compute(x):" in html_text

    # Passing msedge_path="" guarantees clean fallback to HTML
    fallback_path, actual_fmt = export_pdf(
        meta,
        chapters_with_blocks,
        assets_dir,
        tmp_path / "out.pdf",
        mode="persian",
        msedge_path="",
    )
    assert actual_fmt == "html"
    assert fallback_path.suffix == ".html"
    assert fallback_path.is_file()


def test_parse_novel_pdf_chapters_ligatures_and_cross_page_stitch(tmp_path: Path) -> None:
    joined = _join_prose_lines(["Winston looked at the \ufb01rst \ufb02oor and sim\u00ad-", "ply walked."])
    assert joined == "Winston looked at the first floor and simply walked."

    pdf_path = tmp_path / "novel.pdf"
    doc = fitz.open()

    p1 = doc.new_page(width=612, height=792)
    p1.insert_text((72, 90), "Chapter 1", fontname="helv", fontsize=12)
    p1.insert_textbox(
        fitz.Rect(72, 130, 520, 220),
        "Winston looked out at the first cold April wind and walked down the",
        fontname="helv",
        fontsize=11,
    )
    p1.insert_text((300, 760), "5", fontname="helv", fontsize=10)

    p2 = doc.new_page(width=612, height=792)
    p2.insert_textbox(
        fitz.Rect(72, 90, 520, 180),
        "dark corridor of Victory Mansions without looking back.",
        fontname="helv",
        fontsize=11,
    )
    p2.insert_text((300, 760), "6", fontname="helv", fontsize=10)

    p3 = doc.new_page(width=612, height=792)
    p3.insert_text((72, 90), "Chapter 2", fontname="helv", fontsize=12)
    p3.insert_textbox(
        fitz.Rect(72, 130, 520, 200),
        "As he opened the door, Mrs Parsons stood outside.",
        fontname="helv",
        fontsize=11,
    )

    doc.save(str(pdf_path))
    doc.close()

    parsed = parse_pdf(pdf_path, book_id="novel1", assets_dir=tmp_path / "assets")
    assert [c.title for c in parsed.chapters] == ["Chapter 1", "Chapter 2"]

    ch1_paras = [
        b.source_text
        for b in parsed.blocks
        if b.chapter_index == 0 and b.block_type == BlockType.PARAGRAPH
    ]
    assert len(ch1_paras) == 1
    assert "first cold April wind" in ch1_paras[0]
    assert "walked down the dark corridor of Victory Mansions" in ch1_paras[0]


def test_semicolon_literary_prose_is_paragraph_while_code_stays_code(tmp_path: Path) -> None:
    pdf_path = tmp_path / "semicolon_prose.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)

    prose_with_semicolons = (
        "The hallway smelt of boiled cabbage and old rag mats;\n"
        "at one end of it a coloured poster had been tacked to the wall;\n"
        "it depicted simply an enormous face, more than a metre wide;\n"
        "the face of a man of about forty-five, with a heavy black moustache."
    )
    page.insert_textbox(
        fitz.Rect(72, 90, 520, 220),
        prose_with_semicolons,
        fontname="helv",
        fontsize=11,
    )
    page.insert_textbox(
        fitz.Rect(72, 260, 520, 340),
        "def greet(name):\n    return f'Hello {name}'",
        fontname="cour",
        fontsize=10,
    )
    page.insert_textbox(
        fitz.Rect(72, 360, 520, 440),
        "int count = 0;\ncount = computeValue(count);",
        fontname="helv",
        fontsize=10,
    )

    doc.save(str(pdf_path))
    doc.close()

    parsed = parse_pdf(pdf_path, book_id="semi1", assets_dir=tmp_path / "assets")
    prose_blocks = [b for b in parsed.blocks if "hallway smelt" in b.source_text]
    assert len(prose_blocks) == 1
    assert prose_blocks[0].block_type == BlockType.PARAGRAPH
    assert prose_blocks[0].translatable is True

    code_blocks = [b for b in parsed.blocks if b.block_type == BlockType.CODE]
    assert len(code_blocks) == 2
    assert any("def greet" in b.source_text for b in code_blocks)
    assert any("computeValue" in b.source_text for b in code_blocks)


def test_cross_page_stitch_before_proper_noun(tmp_path: Path) -> None:
    pdf_path = tmp_path / "stitch_proper.pdf"
    doc = fitz.open()

    p1 = doc.new_page(width=612, height=792)
    p1.insert_text((72, 90), "Chapter 1", fontname="helv", fontsize=12)
    p1.insert_textbox(
        fitz.Rect(72, 130, 520, 200),
        "He moved over to the window, keeping well back,",
        fontname="helv",
        fontsize=11,
    )

    p2 = doc.new_page(width=612, height=792)
    p2.insert_textbox(
        fitz.Rect(72, 90, 520, 180),
        "Winston turned round abruptly.",
        fontname="helv",
        fontsize=11,
    )

    doc.save(str(pdf_path))
    doc.close()

    parsed = parse_pdf(pdf_path, book_id="stitch1", assets_dir=tmp_path / "assets")
    paras = [b.source_text for b in parsed.blocks if b.block_type == BlockType.PARAGRAPH]
    assert len(paras) == 1
    assert paras[0] == "He moved over to the window, keeping well back, Winston turned round abruptly."


def test_generate_export_html_avoids_duplicate_chapter_title() -> None:
    book = BookMeta(
        id="b1",
        title="Nineteen Eighty-Four",
        author="George Orwell",
        format="pdf",
        file_path="dummy.pdf",
    )
    ch0 = ChapterMeta(book_id="b1", index=0, title="Chapter 1")
    ch1 = ChapterMeta(book_id="b1", index=1, title="Front Matter")

    blocks_ch0 = [
        BookBlock(
            id="b1_c0_hf",
            book_id="b1",
            chapter_index=0,
            order_index=0,
            block_type=BlockType.HEADER_FOOTER,
            source_text="1",
            translatable=False,
        ),
        BookBlock(
            id="b1_c0_h1",
            book_id="b1",
            chapter_index=0,
            order_index=1,
            block_type=BlockType.HEADING,
            source_text="  CHAPTER   1 ",
            translated_text="فصل ۱",
            level=1,
        ),
        BookBlock(
            id="b1_c0_p1",
            book_id="b1",
            chapter_index=0,
            order_index=2,
            block_type=BlockType.PARAGRAPH,
            source_text="It was a bright cold day in April.",
            translated_text="روز سرد و روشنی در ماه آوریل بود.",
        ),
    ]
    blocks_ch1 = [
        BookBlock(
            id="b1_c1_p1",
            book_id="b1",
            chapter_index=1,
            order_index=0,
            block_type=BlockType.PARAGRAPH,
            source_text="Preface text.",
            translated_text="متن پیشگفتار.",
        ),
    ]

    html_out = generate_export_html(
        book,
        [(ch0, blocks_ch0), (ch1, blocks_ch1)],
        assets_dir=".",
        mode="bilingual",
    )
    assert '<h2 class="chapter-title">Chapter 1</h2>' not in html_out
    assert html_out.count('<h2 class="en-block en-heading"') == 1
    assert "فصل ۱" in html_out
    assert '<h2 class="chapter-title">Front Matter</h2>' in html_out
    assert "@media print" in html_out


def test_export_pdf_passes_no_pdf_header_footer(tmp_path: Path, monkeypatch) -> None:
    book = BookMeta(
        id="b1",
        title="Test Book",
        author="",
        format="pdf",
        file_path="dummy.pdf",
    )
    ch0 = ChapterMeta(book_id="b1", index=0, title="Chapter 1")
    blk = BookBlock(
        id="b1_c0_p1",
        book_id="b1",
        chapter_index=0,
        order_index=0,
        block_type=BlockType.PARAGRAPH,
        source_text="Hello world.",
        translated_text="سلام دنیا.",
    )
    recorded_cmds: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        recorded_cmds.append(list(cmd))
        pdf_arg = next(arg for arg in cmd if arg.startswith("--print-to-pdf="))
        out_pdf = Path(pdf_arg.split("=", 1)[1])
        out_pdf.write_bytes(b"%PDF-1.4\n%mock\n")

        class _Proc:
            returncode = 0

        return _Proc()

    monkeypatch.setattr("books.backend.pdf_exporter.subprocess.run", fake_run)
    out_path, fmt = export_pdf(
        book,
        [(ch0, [blk])],
        assets_dir=tmp_path,
        output_pdf_path=tmp_path / "book.pdf",
        mode="bilingual",
        msedge_path="C:/fake/msedge.exe",
    )
    assert fmt == "pdf"
    assert out_path.is_file()
    assert len(recorded_cmds) == 1
    assert "--no-pdf-header-footer" in recorded_cmds[0]
    assert "--print-to-pdf-no-header" in recorded_cmds[0]
