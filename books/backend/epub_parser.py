"""EPUB parser and bilingual/RTL Persian EPUB exporter using ebooklib + BeautifulSoup."""

from __future__ import annotations

import json
import posixpath
import re
import warnings
from pathlib import Path
from typing import Any, Literal

import ebooklib
from bs4 import BeautifulSoup, NavigableString, Tag, XMLParsedAsHTMLWarning
from ebooklib import epub

from books.backend.models import BlockType, BookBlock, ChapterMeta, ParsedBook

_WHITESPACE_RE = re.compile(r"\s+")

_FA_BILINGUAL_CSS = """\
/* Embedded RTL Persian Bilingual Styles */
.fa-trans {
  direction: rtl;
  unicode-bidi: plaintext;
  text-align: right;
  font-family: "Vazirmatn", "Tahoma", "Segoe UI", sans-serif;
  line-height: 1.9;
  margin: 0.4em 0 1em 0;
  padding: 0.35em 0.75em;
  border-right: 3px solid #7c3aed;
  background-color: rgba(124, 58, 237, 0.06);
  border-radius: 4px;
}

.fa-trans.fa-heading {
  font-weight: 700;
  background-color: transparent;
  border-right-width: 4px;
  margin-top: 0.25em;
}

.fa-trans.fa-persian-only {
  background-color: transparent;
  border-right: none;
  padding: 0;
}

pre, code, .code, math, .math, .katex, .MathJax {
  direction: ltr;
  unicode-bidi: isolate;
  text-align: left;
}
"""


def _clean_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _sanitize_rel_path(raw_path: str) -> str:
    """Normalize an internal EPUB path and prevent directory traversal."""
    normalized = posixpath.normpath(raw_path.replace("\\", "/")).lstrip("/")
    parts = [p for p in normalized.split("/") if p not in ("", ".", "..")]
    return "/".join(parts)


def _resolve_asset_href(chapter_href: str, src: str) -> str:
    if not src or src.startswith(("http://", "https://", "data:")):
        return src
    src_clean = src.split("#", 1)[0].split("?", 1)[0]
    base_dir = posixpath.dirname(chapter_href.replace("\\", "/"))
    joined = posixpath.join(base_dir, src_clean) if base_dir else src_clean
    return _sanitize_rel_path(joined)


def _flatten_toc(toc_items: Any) -> dict[str, str]:
    """Map normalized EPUB href (without fragment) -> chapter title."""
    mapping: dict[str, str] = {}
    if not toc_items:
        return mapping

    def _walk(node: Any) -> None:
        if isinstance(node, (list, tuple)):
            for child in node:
                _walk(child)
        elif isinstance(node, epub.Link):
            href = _sanitize_rel_path(node.href.split("#", 1)[0])
            if href and node.title and href not in mapping:
                mapping[href] = _clean_text(node.title)
        elif isinstance(node, epub.Section):
            if getattr(node, "href", None) and getattr(node, "title", None):
                href = _sanitize_rel_path(node.href.split("#", 1)[0])
                if href and href not in mapping:
                    mapping[href] = _clean_text(node.title)
        elif hasattr(node, "href") and hasattr(node, "title"):
            href = _sanitize_rel_path(str(node.href).split("#", 1)[0])
            if href and node.title and href not in mapping:
                mapping[href] = _clean_text(str(node.title))

    _walk(toc_items)
    return mapping


def _has_class_matching(tag: Tag, keywords: tuple[str, ...]) -> bool:
    classes = tag.get("class") or []
    if isinstance(classes, str):
        classes = classes.split()
    joined = " ".join(c.lower() for c in classes)
    return any(kw in joined for kw in keywords)


def _is_footnote_tag(tag: Tag) -> bool:
    epub_type = str(tag.get("epub:type") or tag.get("type") or "").lower()
    role = str(tag.get("role") or "").lower()
    tag_id = str(tag.get("id") or "").lower()
    if "footnote" in epub_type or "endnote" in epub_type or "footnote" in role:
        return True
    if _has_class_matching(tag, ("footnote", "endnote")):
        return True
    if tag.name == "li" and (tag_id.startswith("fn") or "footnote" in tag_id):
        return True
    return False


def _is_math_tag(tag: Tag) -> bool:
    if tag.name in ("math", "m:math"):
        return True
    if _has_class_matching(tag, ("math", "katex", "mathjax", "mjx-container", "equation")):
        return True
    return False


def _is_code_tag(tag: Tag) -> bool:
    if tag.name == "pre":
        return True
    if tag.name == "div" and _has_class_matching(
        tag, ("highlight", "sourcecode", "codehilite", "listing", "code-block")
    ):
        return True
    if tag.name == "code" and tag.parent and tag.parent.name in ("body", "div", "section"):
        # Block-level standalone <code>
        return True
    return False


def _extract_dom_blocks(root: Tag) -> list[tuple[Tag, BlockType, int]]:
    """Walk DOM in reading order and return (tag, BlockType, heading_level) tuples."""
    results: list[tuple[Tag, BlockType, int]] = []
    heading_tags = {"h1", "h2", "h3", "h4", "h5", "h6"}
    container_tags = {"body", "div", "section", "article", "main", "header", "footer", "nav", "ul", "ol", "dl"}

    def _walk(node: Tag) -> None:
        for child in node.children:
            if isinstance(child, NavigableString):
                continue
            if not isinstance(child, Tag):
                continue
            name = (child.name or "").lower()
            if name in ("script", "style", "head", "meta", "link", "title"):
                continue

            if name in heading_tags:
                if _clean_text(child.get_text(" ", strip=True)):
                    results.append((child, BlockType.HEADING, int(name[1])))
                continue

            if _is_code_tag(child):
                if child.get_text(strip=True):
                    results.append((child, BlockType.CODE, 0))
                continue

            if _is_math_tag(child):
                if child.get_text(strip=True) or name == "math":
                    results.append((child, BlockType.MATH, 0))
                continue

            if name == "table":
                if child.get_text(strip=True) or child.find("img"):
                    results.append((child, BlockType.TABLE, 0))
                continue

            if name == "figure":
                if child.find("img") or child.find("svg"):
                    results.append((child, BlockType.IMAGE, 0))
                elif _clean_text(child.get_text(" ", strip=True)):
                    results.append((child, BlockType.PARAGRAPH, 0))
                continue

            if name in ("img", "svg"):
                results.append((child, BlockType.IMAGE, 0))
                continue

            if _is_footnote_tag(child):
                if child.name in ("aside", "div", "section") and child.find("p"):
                    for p in child.find_all("p"):
                        if _clean_text(p.get_text(" ", strip=True)):
                            results.append((p, BlockType.FOOTNOTE, 0))
                elif _clean_text(child.get_text(" ", strip=True)):
                    results.append((child, BlockType.FOOTNOTE, 0))
                continue

            if name in ("p", "blockquote", "li", "dt", "dd"):
                text = _clean_text(child.get_text(" ", strip=True))
                img = child.find("img")
                if img is not None and not text:
                    results.append((img, BlockType.IMAGE, 0))
                    continue
                if text:
                    results.append((child, BlockType.PARAGRAPH, 0))
                # Also emit any embedded block images inside the paragraph separately if needed
                elif child.find("svg"):
                    results.append((child, BlockType.IMAGE, 0))
                continue

            if name in container_tags or child.find(
                ["p", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "table", "figure", "img", "blockquote", "li", "math"]
            ):
                _walk(child)
            else:
                text = _clean_text(child.get_text(" ", strip=True))
                if text:
                    results.append((child, BlockType.PARAGRAPH, 0))

    _walk(root)
    return results


def _make_soup(raw_bytes: bytes) -> BeautifulSoup:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        try:
            return BeautifulSoup(raw_bytes, "lxml")
        except Exception:
            return BeautifulSoup(raw_bytes, "html.parser")


def _read_epub_safe(epub_path: Path) -> epub.EpubBook:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return epub.read_epub(str(epub_path))


def parse_epub(epub_path: str | Path, book_id: str, assets_dir: str | Path) -> ParsedBook:
    """Parse an EPUB file into chapters, structured blocks, and extracted media assets."""
    epub_file = Path(epub_path)
    assets_root = Path(assets_dir)
    assets_root.mkdir(parents=True, exist_ok=True)

    book = _read_epub_safe(epub_file)

    title_meta = book.get_metadata("DC", "title")
    title = _clean_text(title_meta[0][0]) if title_meta and title_meta[0] else epub_file.stem
    author_meta = book.get_metadata("DC", "creator")
    author = _clean_text(author_meta[0][0]) if author_meta and author_meta[0] else ""

    # Extract images & static assets so the reader can serve them via /api/books/{id}/assets/...
    for item in book.get_items():
        if item.get_type() in (ebooklib.ITEM_IMAGE, ebooklib.ITEM_COVER):
            rel = _sanitize_rel_path(item.get_name())
            if not rel:
                continue
            dest = assets_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(item.get_content())

    toc_titles = _flatten_toc(book.toc)

    chapters: list[ChapterMeta] = []
    blocks: list[BookBlock] = []

    spine_items: list[epub.EpubHtml] = []
    for entry in book.spine:
        item_id = entry[0] if isinstance(entry, tuple) else entry
        if item_id == "nav":
            continue
        item = book.get_item_with_id(item_id)
        if item is not None and item.get_type() == ebooklib.ITEM_DOCUMENT:
            spine_items.append(item)

    if not spine_items:
        spine_items = [
            it for it in book.get_items_of_type(ebooklib.ITEM_DOCUMENT)
            if "nav" not in (it.get_name() or "").lower()
        ]

    chapter_idx = 0
    for item in spine_items:
        item_href = _sanitize_rel_path(item.get_name())
        soup = _make_soup(item.get_content())
        body = soup.body or soup
        dom_blocks = _extract_dom_blocks(body)
        if not dom_blocks:
            continue

        # Determine chapter title from TOC -> first heading -> fallback
        ch_title = toc_titles.get(item_href, "")
        if not ch_title:
            for tag, btype, _lvl in dom_blocks:
                if btype == BlockType.HEADING:
                    ch_title = _clean_text(tag.get_text(" ", strip=True))
                    break
        if not ch_title:
            ch_title = f"Chapter {chapter_idx + 1}"

        ch_blocks: list[BookBlock] = []
        for order_idx, (tag, btype, lvl) in enumerate(dom_blocks):
            block_id = f"{book_id}_c{chapter_idx}_b{order_idx}"
            asset_path = ""
            html_fragment = ""
            translatable = btype not in (
                BlockType.CODE,
                BlockType.MATH,
                BlockType.TABLE,
                BlockType.IMAGE,
                BlockType.HEADER_FOOTER,
            )

            if btype == BlockType.CODE:
                source_text = tag.get_text("\n", strip=False).strip("\n")
                html_fragment = str(tag)
            elif btype == BlockType.MATH:
                source_text = _clean_text(tag.get_text(" ", strip=True)) or "[Math]"
                html_fragment = str(tag)
            elif btype == BlockType.TABLE:
                source_text = _clean_text(tag.get_text(" ", strip=True))
                html_fragment = str(tag)
            elif btype == BlockType.IMAGE:
                img_tag = tag if tag.name == "img" else tag.find("img")
                caption_tag = tag.find("figcaption") if tag.name == "figure" else None
                if img_tag is not None:
                    src = str(img_tag.get("src") or "")
                    asset_path = _resolve_asset_href(item_href, src)
                    alt = _clean_text(str(img_tag.get("alt") or ""))
                else:
                    alt = ""
                caption = _clean_text(caption_tag.get_text(" ", strip=True)) if caption_tag else ""
                source_text = caption or alt or "[Image]"
                html_fragment = str(tag)
            else:
                source_text = _clean_text(tag.get_text(" ", strip=True))
                if btype == BlockType.FOOTNOTE:
                    meta = json.dumps({"footnote_id": tag.get("id") or ""})
                else:
                    meta = "{}"
                ch_blocks.append(
                    BookBlock(
                        id=block_id,
                        book_id=book_id,
                        chapter_index=chapter_idx,
                        order_index=order_idx,
                        block_type=btype,
                        source_text=source_text,
                        html_fragment=html_fragment,
                        asset_path=asset_path,
                        level=lvl,
                        translatable=translatable,
                        meta_json=meta,
                    )
                )
                continue

            ch_blocks.append(
                BookBlock(
                    id=block_id,
                    book_id=book_id,
                    chapter_index=chapter_idx,
                    order_index=order_idx,
                    block_type=btype,
                    source_text=source_text,
                    html_fragment=html_fragment,
                    asset_path=asset_path,
                    level=lvl,
                    translatable=translatable,
                )
            )

        translatable_count = sum(1 for b in ch_blocks if b.translatable)
        chapters.append(
            ChapterMeta(
                book_id=book_id,
                index=chapter_idx,
                title=ch_title,
                href=item_href,
                block_count=len(ch_blocks),
                translatable_count=translatable_count,
                translated_count=0,
            )
        )
        blocks.extend(ch_blocks)
        chapter_idx += 1

    return ParsedBook(title=title, author=author, chapters=chapters, blocks=blocks)


def export_epub(
    epub_path: str | Path,
    chapters_with_blocks: list[tuple[ChapterMeta, list[BookBlock]]],
    output_path: str | Path,
    mode: Literal["bilingual", "persian"] = "bilingual",
) -> Path:
    """Export an EPUB with injected RTL Persian translations and embedded RTL stylesheet."""
    src_path = Path(epub_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    book = _read_epub_safe(src_path)

    css_name = "styles/fa-bilingual.css"
    css_item = epub.EpubItem(
        uid="fa_bilingual_css",
        file_name=css_name,
        media_type="text/css",
        content=_FA_BILINGUAL_CSS.encode("utf-8"),
    )
    book.add_item(css_item)

    # Index chapters by href and sequentially for matching
    by_href: dict[str, list[BookBlock]] = {}
    seq_chapters: list[list[BookBlock]] = []
    for ch_meta, ch_blocks in chapters_with_blocks:
        seq_chapters.append(ch_blocks)
        if ch_meta.href:
            by_href[_sanitize_rel_path(ch_meta.href)] = ch_blocks

    spine_items: list[epub.EpubHtml] = []
    for entry in book.spine:
        item_id = entry[0] if isinstance(entry, tuple) else entry
        if item_id == "nav":
            continue
        item = book.get_item_with_id(item_id)
        if item is not None and item.get_type() == ebooklib.ITEM_DOCUMENT:
            spine_items.append(item)

    if not spine_items:
        spine_items = [
            it for it in book.get_items_of_type(ebooklib.ITEM_DOCUMENT)
            if "nav" not in (it.get_name() or "").lower()
        ]

    seq_cursor = 0
    for item in spine_items:
        item_href = _sanitize_rel_path(item.get_name())
        soup = _make_soup(item.get_content())
        body = soup.body or soup
        dom_blocks = _extract_dom_blocks(body)
        if not dom_blocks:
            continue

        ch_blocks = by_href.get(item_href)
        if ch_blocks is None and seq_cursor < len(seq_chapters):
            ch_blocks = seq_chapters[seq_cursor]
        seq_cursor += 1
        if not ch_blocks:
            continue

        # Ensure <head> links to embedded RTL stylesheet using relative path
        head = soup.head
        if head is None and soup.html is not None:
            head = soup.new_tag("head")
            soup.html.insert(0, head)
        if head is not None:
            depth = item_href.count("/")
            rel_css = ("../" * depth) + css_name
            link_tag = soup.new_tag("link", rel="stylesheet", type="text/css", href=rel_css)
            head.append(link_tag)

        # Match DOM blocks in order against stored BookBlocks
        for idx, (tag, btype, lvl) in enumerate(dom_blocks):
            if idx >= len(ch_blocks):
                break
            block = ch_blocks[idx]
            if not block.translatable or not block.translated_text.strip():
                continue

            fa_text = block.translated_text.strip()
            if mode == "bilingual":
                if btype == BlockType.HEADING:
                    trans_tag = soup.new_tag(f"h{max(1, min(6, lvl or 2))}")
                    trans_tag["class"] = "fa-trans fa-heading"
                else:
                    trans_tag = soup.new_tag("p")
                    trans_tag["class"] = "fa-trans"
                trans_tag["dir"] = "rtl"
                trans_tag["lang"] = "fa"
                trans_tag.string = fa_text
                tag.insert_after(trans_tag)
            else:
                # Persian-only: replace prose element text with RTL Persian while keeping code/math/table/image
                tag.clear()
                tag.string = fa_text
                existing_cls = tag.get("class") or []
                if isinstance(existing_cls, str):
                    existing_cls = existing_cls.split()
                tag["class"] = [*existing_cls, "fa-trans", "fa-persian-only"]
                tag["dir"] = "rtl"
                tag["lang"] = "fa"

        item.set_content(str(soup).encode("utf-8"))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        epub.write_epub(str(out_path), book)
    return out_path
