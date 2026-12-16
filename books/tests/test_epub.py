"""Tests for EPUB parsing and bilingual/RTL Persian EPUB export."""

from __future__ import annotations

import base64
import warnings
from pathlib import Path

from bs4 import BeautifulSoup
from ebooklib import epub

from books.backend.epub_parser import export_epub, parse_epub
from books.backend.models import BlockType

# Minimal valid 1x1 PNG
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ZkAAAAASUVORK5CYII="
)


def create_sample_epub(dest: Path) -> Path:
    book = epub.EpubBook()
    book.set_identifier("test-book-001")
    book.set_title("Synthetic Programming Tale")
    book.set_language("en")
    book.add_author("Ada Tester")

    img_item = epub.EpubItem(
        uid="img_1",
        file_name="images/diagram.png",
        media_type="image/png",
        content=_TINY_PNG,
    )
    book.add_item(img_item)

    ch1 = epub.EpubHtml(title="Chapter 1: Dawn", file_name="chap1.xhtml", lang="en")
    ch1.content = """\
    <html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
      <head><title>Chapter 1: Dawn</title></head>
      <body>
        <h1>Chapter 1: Dawn</h1>
        <p>The morning fog drifted quietly across the harbor.</p>
        <pre><code>def greet(name: str) -&gt; str:\n    return f"Hello, {name}"</code></pre>
        <div class="math">E = mc^2 + \\alpha</div>
        <table><tr><th>Key</th><th>Value</th></tr><tr><td>pi</td><td>3.14</td></tr></table>
        <figure>
          <img src="images/diagram.png" alt="Harbor sketch" />
          <figcaption>Figure 1: Harbor sketch</figcaption>
        </figure>
        <aside epub:type="footnote" id="fn1"><p>A historical note on the old pier.</p></aside>
      </body>
    </html>
    """

    ch2 = epub.EpubHtml(title="Chapter 2: Dusk", file_name="chap2.xhtml", lang="en")
    ch2.content = """\
    <html xmlns="http://www.w3.org/1999/xhtml">
      <head><title>Chapter 2: Dusk</title></head>
      <body>
        <h2>Dusk Falls</h2>
        <p>Lanterns flickered along the stone walkway.</p>
      </body>
    </html>
    """

    book.add_item(ch1)
    book.add_item(ch2)
    book.toc = (
        epub.Link("chap1.xhtml", "Chapter 1: Dawn", "chap1"),
        epub.Link("chap2.xhtml", "Chapter 2: Dusk", "chap2"),
    )
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", ch1, ch2]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        epub.write_epub(str(dest), book)
    return dest


def test_parse_epub_extracts_structure_assets_and_blocks(tmp_path: Path) -> None:
    epub_path = create_sample_epub(tmp_path / "sample.epub")
    assets_dir = tmp_path / "assets"

    parsed = parse_epub(epub_path, book_id="book1", assets_dir=assets_dir)

    assert parsed.title == "Synthetic Programming Tale"
    assert parsed.author == "Ada Tester"
    assert len(parsed.chapters) == 2
    assert parsed.chapters[0].title == "Chapter 1: Dawn"
    assert parsed.chapters[1].title == "Chapter 2: Dusk"
    assert (assets_dir / "images" / "diagram.png").is_file()

    ch0_blocks = [b for b in parsed.blocks if b.chapter_index == 0]
    types = [b.block_type for b in ch0_blocks]
    assert types == [
        BlockType.HEADING,
        BlockType.PARAGRAPH,
        BlockType.CODE,
        BlockType.MATH,
        BlockType.TABLE,
        BlockType.IMAGE,
        BlockType.FOOTNOTE,
    ]

    # Code, math, table, image must be marked non-translatable
    assert ch0_blocks[0].translatable is True
    assert ch0_blocks[1].translatable is True
    assert ch0_blocks[2].translatable is False
    assert "def greet" in ch0_blocks[2].source_text
    assert ch0_blocks[3].translatable is False
    assert ch0_blocks[4].translatable is False
    assert ch0_blocks[5].translatable is False
    assert ch0_blocks[5].asset_path == "images/diagram.png"
    assert ch0_blocks[6].translatable is True


def test_export_epub_bilingual_and_persian_modes(tmp_path: Path) -> None:
    epub_path = create_sample_epub(tmp_path / "sample.epub")
    parsed = parse_epub(epub_path, book_id="book1", assets_dir=tmp_path / "assets")

    # Populate translations for translatable blocks
    for idx, blk in enumerate(parsed.blocks):
        if blk.translatable:
            blk.translated_text = f"ترجمه فارسی شماره {idx}"

    chapters_with_blocks = [
        (ch, [b for b in parsed.blocks if b.chapter_index == ch.index])
        for ch in parsed.chapters
    ]

    bilingual_out = export_epub(
        epub_path, chapters_with_blocks, tmp_path / "out_bilingual.epub", mode="bilingual"
    )
    assert bilingual_out.is_file()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        re_read = epub.read_epub(str(bilingual_out))

    css_items = [it for it in re_read.get_items() if "fa-bilingual.css" in (it.get_name() or "")]
    assert len(css_items) == 1
    assert b"direction: rtl" in css_items[0].get_content()

    chap1_doc = next(it for it in re_read.get_items() if "chap1.xhtml" in (it.get_name() or ""))
    soup = BeautifulSoup(chap1_doc.get_content(), "html.parser")
    fa_nodes = soup.find_all(class_="fa-trans")
    assert len(fa_nodes) >= 3
    assert all(node.get("dir") == "rtl" for node in fa_nodes)
    # Original English paragraph and preserved code block both remain in bilingual mode
    assert "morning fog" in soup.get_text()
    assert "def greet" in soup.find("pre").get_text()

    # Persian-only mode replaces prose while preserving code
    persian_out = export_epub(
        epub_path, chapters_with_blocks, tmp_path / "out_persian.epub", mode="persian"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        re_read_fa = epub.read_epub(str(persian_out))
    chap1_fa = next(it for it in re_read_fa.get_items() if "chap1.xhtml" in (it.get_name() or ""))
    soup_fa = BeautifulSoup(chap1_fa.get_content(), "html.parser")
    assert "morning fog" not in soup_fa.get_text()
    assert "ترجمه فارسی شماره" in soup_fa.get_text()
    assert "def greet" in soup_fa.find("pre").get_text()
