"""Layout-aware PDF parser using PyMuPDF (fitz) with 1/2-column reading order & block classification."""

from __future__ import annotations

import html
import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz

from books.backend.models import BlockType, BookBlock, ChapterMeta, ParsedBook

_MONO_FONT_HINTS = (
    "mono",
    "courier",
    "consolas",
    "menlo",
    "fira",
    "sourcecode",
    "inconsolata",
    "jetbrains",
    "hack",
    "fixed",
    "typewriter",
    "cmtt",
)

_MATH_FONT_HINTS = (
    "cmmi",
    "cmsy",
    "cmex",
    "msbm",
    "msam",
    "symbol",
    "cambriamath",
    "stix",
    "mt extra",
    "asana",
    "latinmodernmath",
    "texgyre",
)

_MATH_CHARS = set("∑∫∂∇∀∃∈∉⊂⊃⊆⊇∪∩≤≥≠≈≡→←↔⇒⇔λαβγδεθικμνξπρστυφχψωΔΘΛΞΠΣΦΨΩ×÷√∞±∓⋅∘⊗⊕")
_CODE_LINE_PREFIXES = (
    "def ",
    "class ",
    "import ",
    "from ",
    "return ",
    "function ",
    "const ",
    "let ",
    "var ",
    "public ",
    "private ",
    "#include",
    "for (",
    "while (",
    "if (",
    "SELECT ",
    "CREATE TABLE",
)
_PAGE_NUM_RE = re.compile(r"^(?:page\s*)?\d{1,5}(?:\s*/\s*\d{1,5})?$", re.IGNORECASE)
_EQ_TAG_RE = re.compile(r"\(\d+(?:\.\d+)?\)\s*$")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_NOVEL_HEADING_RE = re.compile(
    r"^(?:PART\s+(?:ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN|[IVXLC]+|\d+)|"
    r"CHAPTER\s+(?:[IVXLC]+|\d+|ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN)\b.*|"
    r"APPENDIX\.?(?:\s+.*)?|PROLOGUE|EPILOGUE)$",
    re.IGNORECASE,
)
_LIGATURE_MAP = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "ft",
        "\ufb06": "st",
        "\u00ad": "",
    }
)
_TERMINAL_PUNCT = (".", "!", "?", ":", '"', "'", "”", "’", "…", "—", ")", "]")
_SENTENCE_END_PUNCT = (".", "!", "?", ":", "…")
_STRONG_CODE_OPS = ("=>", "::", "!=", "==", "->")
_CODE_CALL_BEFORE_SEMI_RE = re.compile(r"[A-Za-z0-9_\]\)]\(")
_CODE_IDENT_RE = re.compile(
    r"\b(?:[a-z]+_[a-z0-9_]+|[a-z]+[A-Z][A-Za-z0-9]*)\b|"
    r"\b[A-Za-z_]{2,}\.[A-Za-z_]{2,}"
)
_LIST_ITEM_RE = re.compile(r"^(?:\d{1,3}[.)]\s+|[•●◦▪▫–—*-]\s+)")


@dataclass
class _RawPageItem:
    page_num: int
    x0: float
    y0: float
    x1: float
    y1: float
    block_type: BlockType
    source_text: str
    html_fragment: str = ""
    asset_path: str = ""
    level: int = 0
    meta: dict[str, Any] | None = None


def _bbox_contains_center(outer: tuple[float, float, float, float], inner: tuple[float, float, float, float]) -> bool:
    cx = (inner[0] + inner[2]) * 0.5
    cy = (inner[1] + inner[3]) * 0.5
    return outer[0] - 2 <= cx <= outer[2] + 2 and outer[1] - 2 <= cy <= outer[3] + 2


def _is_mono_font(font_name: str, flags: int) -> bool:
    lower = font_name.lower()
    if any(hint in lower for hint in _MONO_FONT_HINTS):
        return True
    # PyMuPDF font flag bit 3 (value 8) = monospace
    return bool(flags & 8)


def _is_math_font(font_name: str) -> bool:
    lower = font_name.lower()
    return any(hint in lower for hint in _MATH_FONT_HINTS)


def _is_bold_font(font_name: str, flags: int) -> bool:
    lower = font_name.lower()
    if "bold" in lower or "black" in lower or "semibold" in lower or "heavy" in lower:
        return True
    # PyMuPDF font flag bit 4 (value 16) = bold
    return bool(flags & 16)


def _join_prose_lines(lines: list[str]) -> str:
    """Join PDF text lines into clean prose, normalizing ligatures and line-break hyphens."""
    out_parts: list[str] = []
    for raw in lines:
        cleaned = raw.translate(_LIGATURE_MAP)
        line = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
        if not line:
            continue
        if out_parts and out_parts[-1].endswith("-") and len(out_parts[-1]) >= 2 and line[0].islower():
            out_parts[-1] = out_parts[-1][:-1] + line
        else:
            out_parts.append(line)
    return " ".join(out_parts).strip()


def _is_strong_code_line(line: str) -> bool:
    """Return True for unmistakable code syntax lines, excluding ordinary prose ending in ';'."""
    s = line.strip()
    if not s:
        return False
    if s.startswith(_CODE_LINE_PREFIXES):
        return True
    if s.endswith(("{", "}")):
        return True
    if any(op in s for op in _STRONG_CODE_OPS) and "(" in s and ")" in s:
        return True
    if s.endswith(";"):
        body = s[:-1].rstrip()
        if not body:
            return False
        if "=" in body or body.endswith(("++", "--")) or "::" in body or "->" in body:
            return True
        if body in ("break", "continue", "return", "pass"):
            return True
        if _CODE_CALL_BEFORE_SEMI_RE.search(body):
            return True
        if _CODE_IDENT_RE.search(body):
            return True
    return False


def _estimate_body_font_size(doc: fitz.Document) -> float:
    sizes: list[float] = []
    sample_pages = min(len(doc), 25)
    for idx in range(sample_pages):
        page = doc[idx]
        d = page.get_text("dict")
        for blk in d.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for line in blk.get("lines", []):
                for span in line.get("spans", []):
                    txt = (span.get("text") or "").strip()
                    sz = float(span.get("size") or 0)
                    if txt and sz > 0:
                        # Weight by text length (capped) so body prose dominates
                        weight = min(len(txt), 40)
                        sizes.extend([round(sz, 1)] * max(1, weight // 5))
    return statistics.median(sizes) if sizes else 11.0


def _table_to_html(rows: list[list[str | None]]) -> tuple[str, str]:
    """Convert extracted table cells to clean HTML and plain-text representation."""
    html_rows: list[str] = []
    text_rows: list[str] = []
    for r_idx, row in enumerate(rows):
        tag = "th" if r_idx == 0 else "td"
        cells_html: list[str] = []
        cells_txt: list[str] = []
        for cell in row:
            val = _MULTI_SPACE_RE.sub(" ", (cell or "").replace("\n", " ")).strip()
            cells_html.append(f"<{tag}>{html.escape(val)}</{tag}>")
            cells_txt.append(val)
        html_rows.append("<tr>" + "".join(cells_html) + "</tr>")
        text_rows.append(" | ".join(cells_txt))
    return "<table>" + "".join(html_rows) + "</table>", "\n".join(text_rows).strip()


def _classify_text_block(
    blk: dict[str, Any],
    page_height: float,
    body_size: float,
) -> tuple[BlockType, str, int]:
    """Classify a PyMuPDF text block dict into BlockType, cleaned text, and heading level."""
    x0, y0, x1, y1 = blk["bbox"]
    raw_lines: list[str] = []
    total_chars = 0
    mono_chars = 0
    math_font_chars = 0
    bold_chars = 0
    span_sizes: list[float] = []

    for line in blk.get("lines", []):
        line_parts: list[str] = []
        for span in line.get("spans", []):
            txt = span.get("text") or ""
            if not txt:
                continue
            line_parts.append(txt)
            stripped = txt.strip()
            n = len(stripped)
            if n == 0:
                continue
            font_name = str(span.get("font") or "")
            flags = int(span.get("flags") or 0)
            size = float(span.get("size") or body_size)
            total_chars += n
            span_sizes.extend([size] * n)
            if _is_mono_font(font_name, flags):
                mono_chars += n
            if _is_math_font(font_name):
                math_font_chars += n
            if _is_bold_font(font_name, flags):
                bold_chars += n
        joined_line = "".join(line_parts).rstrip()
        if joined_line.strip():
            raw_lines.append(joined_line)

    if not raw_lines or total_chars == 0:
        return BlockType.PARAGRAPH, "", 0

    raw_text = "\n".join(raw_lines)
    prose_text = _join_prose_lines(raw_lines)
    median_size = statistics.median(span_sizes) if span_sizes else body_size

    # Header / Footer detection
    near_top = y0 < page_height * 0.065
    near_bottom = y1 > page_height * 0.935
    if (near_top or near_bottom) and (len(prose_text) <= 90 or _PAGE_NUM_RE.match(prose_text)):
        return BlockType.HEADER_FOOTER, prose_text, 0
    if _PAGE_NUM_RE.match(prose_text) and (y0 < page_height * 0.12 or y1 > page_height * 0.88):
        return BlockType.HEADER_FOOTER, prose_text, 0

    # Code detection (monospace majority or unmistakable multi-line syntax)
    mono_ratio = mono_chars / max(1, total_chars)
    strong_code_hits = sum(1 for ln in raw_lines if _is_strong_code_line(ln))
    code_line_hits = sum(
        1
        for ln in raw_lines
        if _is_strong_code_line(ln) or ln.rstrip().endswith((";", "{", "}"))
    )
    if (
        mono_ratio >= 0.55
        or (mono_ratio >= 0.30 and code_line_hits >= 1)
        or (mono_ratio < 0.30 and len(raw_lines) >= 2 and strong_code_hits >= 2)
    ):
        return BlockType.CODE, raw_text, 0

    # Math detection
    math_font_ratio = math_font_chars / max(1, total_chars)
    non_space = [ch for ch in prose_text if not ch.isspace()]
    math_sym_count = sum(1 for ch in non_space if ch in _MATH_CHARS)
    math_sym_ratio = math_sym_count / max(1, len(non_space))
    looks_like_equation = (
        ("=" in prose_text and (_EQ_TAG_RE.search(prose_text) is not None or math_sym_count >= 1))
        and len(prose_text) <= 160
        and len(prose_text.split()) <= 18
    )
    if math_font_ratio >= 0.35 or math_sym_ratio >= 0.18 or (math_sym_count >= 3 and len(prose_text) < 180) or looks_like_equation:
        return BlockType.MATH, prose_text, 0

    # Heading detection
    if len(prose_text) <= 80 and _NOVEL_HEADING_RE.match(prose_text):
        return BlockType.HEADING, prose_text, 1

    bold_ratio = bold_chars / max(1, total_chars)
    size_ratio = median_size / max(1.0, body_size)
    if size_ratio >= 1.18 and len(prose_text) <= 220:
        level = 1 if size_ratio >= 1.45 else (2 if size_ratio >= 1.25 else 3)
        return BlockType.HEADING, prose_text, level
    if (
        bold_ratio >= 0.8
        and size_ratio >= 1.02
        and len(raw_lines) <= 2
        and len(prose_text) <= 110
        and not prose_text.endswith((".", ",", ";"))
    ):
        return BlockType.HEADING, prose_text, 2

    return BlockType.PARAGRAPH, prose_text, 0


def _order_page_items(items: list[_RawPageItem], page_width: float) -> list[_RawPageItem]:
    """Order blocks in 1-column or 2-column reading order (left column then right column)."""
    if len(items) <= 1:
        return items

    content = [it for it in items if it.block_type != BlockType.HEADER_FOOTER]
    hf = [it for it in items if it.block_type == BlockType.HEADER_FOOTER]

    mid_x = page_width * 0.5
    tol = page_width * 0.04

    left: list[_RawPageItem] = []
    right: list[_RawPageItem] = []
    spans: list[_RawPageItem] = []

    for it in content:
        if it.x1 <= mid_x + tol:
            left.append(it)
        elif it.x0 >= mid_x - tol:
            right.append(it)
        else:
            spans.append(it)

    is_two_column = False
    if len(left) >= 2 and len(right) >= 2:
        is_two_column = True
    elif len(left) >= 1 and len(right) >= 1:
        # Check vertical overlap between left and right columns
        l_top, l_bot = min(i.y0 for i in left), max(i.y1 for i in left)
        r_top, r_bot = min(i.y0 for i in right), max(i.y1 for i in right)
        overlap = min(l_bot, r_bot) - max(l_top, r_top)
        if overlap > 10:
            is_two_column = True

    if not is_two_column:
        ordered = sorted(content, key=lambda i: (round(i.y0, 1), round(i.x0, 1)))
        return ordered + hf

    # Segment vertically around full-width spanning blocks so top title -> 2-col body -> bottom spans
    spans_sorted = sorted(spans, key=lambda i: (i.y0, i.x0))
    ordered: list[_RawPageItem] = []
    band_start = float("-inf")

    for sp in spans_sorted:
        band_left = sorted([i for i in left if band_start <= i.y0 < sp.y0], key=lambda i: (i.y0, i.x0))
        band_right = sorted([i for i in right if band_start <= i.y0 < sp.y0], key=lambda i: (i.y0, i.x0))
        ordered.extend(band_left)
        ordered.extend(band_right)
        ordered.append(sp)
        band_start = sp.y0

    tail_left = sorted([i for i in left if i.y0 >= band_start], key=lambda i: (i.y0, i.x0))
    tail_right = sorted([i for i in right if i.y0 >= band_start], key=lambda i: (i.y0, i.x0))
    ordered.extend(tail_left)
    ordered.extend(tail_right)
    return ordered + hf


def _stitch_cross_page_paragraphs(pages_items: list[list[_RawPageItem]]) -> list[list[_RawPageItem]]:
    """Merge paragraphs split across PDF page boundaries when prose continues mid-sentence."""
    if len(pages_items) <= 1:
        return pages_items

    for p_idx in range(len(pages_items) - 1):
        curr_page = pages_items[p_idx]
        next_page = pages_items[p_idx + 1]
        prev_item = next(
            (it for it in reversed(curr_page) if it.block_type != BlockType.HEADER_FOOTER),
            None,
        )
        next_pos = next(
            (idx for idx, it in enumerate(next_page) if it.block_type != BlockType.HEADER_FOOTER),
            None,
        )
        if prev_item is None or next_pos is None:
            continue
        next_item = next_page[next_pos]
        if prev_item.block_type != BlockType.PARAGRAPH or next_item.block_type != BlockType.PARAGRAPH:
            continue

        prev_txt = prev_item.source_text.rstrip()
        next_txt = next_item.source_text.lstrip()
        if not prev_txt or not next_txt:
            continue

        prev_stripped = prev_txt.rstrip('"\'”’)]')
        continues_hyphen = prev_txt.endswith("-") and len(prev_txt) >= 2 and next_txt[0].islower()
        looks_like_heading_or_list = (
            bool(_NOVEL_HEADING_RE.match(next_txt))
            or next_txt.isupper()
            or bool(_LIST_ITEM_RE.match(next_txt))
        )
        continues_sentence = (
            bool(prev_stripped)
            and (not prev_stripped.endswith(_SENTENCE_END_PUNCT))
            and (not looks_like_heading_or_list)
        )
        if continues_hyphen:
            prev_item.source_text = prev_txt[:-1] + next_txt
            next_page.pop(next_pos)
        elif continues_sentence:
            prev_item.source_text = f"{prev_txt} {next_txt}"
            next_page.pop(next_pos)

    return pages_items


def parse_pdf(pdf_path: str | Path, book_id: str, assets_dir: str | Path) -> ParsedBook:
    """Parse a PDF using PyMuPDF with layout-aware column ordering and block classification."""
    file_path = Path(pdf_path)
    assets_root = Path(assets_dir)
    images_dir = assets_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(file_path))
    try:
        meta = doc.metadata or {}
        title = _MULTI_SPACE_RE.sub(" ", str(meta.get("title") or "")).strip() or file_path.stem
        author = _MULTI_SPACE_RE.sub(" ", str(meta.get("author") or "")).strip()
        body_size = _estimate_body_font_size(doc)
        toc = doc.get_toc() or []

        all_pages_items: list[list[_RawPageItem]] = []

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_width = float(page.rect.width or 612.0)
            page_height = float(page.rect.height or 792.0)
            page_items: list[_RawPageItem] = []
            table_bboxes: list[tuple[float, float, float, float]] = []

            # 1. Detect tables if supported by installed PyMuPDF version
            if hasattr(page, "find_tables"):
                try:
                    found_tables = page.find_tables()
                    for tbl in getattr(found_tables, "tables", []) or []:
                        bbox = tuple(float(v) for v in tbl.bbox)
                        rows = tbl.extract()
                        if rows and len(rows) >= 2:
                            table_bboxes.append(bbox)  # type: ignore[arg-type]
                            tbl_html, tbl_text = _table_to_html(rows)
                            if tbl_text:
                                page_items.append(
                                    _RawPageItem(
                                        page_num=page_idx + 1,
                                        x0=bbox[0],
                                        y0=bbox[1],
                                        x1=bbox[2],
                                        y1=bbox[3],
                                        block_type=BlockType.TABLE,
                                        source_text=tbl_text,
                                        html_fragment=tbl_html,
                                        meta={"page": page_idx + 1, "bbox": list(bbox)},
                                    )
                                )
                except Exception:
                    pass

            # 2. Extract text and image blocks via get_text("dict")
            page_dict = page.get_text("dict")
            img_counter = 0
            for blk in page_dict.get("blocks", []):
                bbox = tuple(float(v) for v in blk.get("bbox", (0, 0, 0, 0)))
                if blk.get("type") == 1:
                    img_bytes = blk.get("image")
                    ext = str(blk.get("ext") or "png").lower()
                    if img_bytes:
                        img_counter += 1
                        rel_asset = f"images/page_{page_idx + 1}_img_{img_counter}.{ext}"
                        (assets_root / rel_asset).write_bytes(img_bytes)
                        page_items.append(
                            _RawPageItem(
                                page_num=page_idx + 1,
                                x0=bbox[0],
                                y0=bbox[1],
                                x1=bbox[2],
                                y1=bbox[3],
                                block_type=BlockType.IMAGE,
                                source_text=f"Figure (Page {page_idx + 1})",
                                html_fragment="",
                                asset_path=rel_asset,
                                meta={"page": page_idx + 1, "bbox": list(bbox)},
                            )
                        )
                    continue

                if blk.get("type") != 0:
                    continue

                if any(_bbox_contains_center(tb, bbox) for tb in table_bboxes):  # type: ignore[arg-type]
                    continue

                btype, text, lvl = _classify_text_block(blk, page_height, body_size)
                if not text:
                    continue

                html_frag = ""
                if btype == BlockType.CODE:
                    html_frag = f"<pre><code>{html.escape(text)}</code></pre>"

                page_items.append(
                    _RawPageItem(
                        page_num=page_idx + 1,
                        x0=bbox[0],
                        y0=bbox[1],
                        x1=bbox[2],
                        y1=bbox[3],
                        block_type=btype,
                        source_text=text,
                        html_fragment=html_frag,
                        level=lvl,
                        meta={"page": page_idx + 1, "bbox": list(bbox)},
                    )
                )

            all_pages_items.append(_order_page_items(page_items, page_width))

        all_pages_items = _stitch_cross_page_paragraphs(all_pages_items)

        # 3. Group ordered items into chapters
        chapters_items: list[tuple[str, list[_RawPageItem]]] = []

        top_toc = [(str(t[1]).strip(), max(1, int(t[2]))) for t in toc if len(t) >= 3 and int(t[0]) == 1 and int(t[2]) >= 1]
        if top_toc:
            # Build page ranges from top-level TOC
            for i, (ch_title, start_page) in enumerate(top_toc):
                end_page = top_toc[i + 1][1] - 1 if i + 1 < len(top_toc) else len(doc)
                if start_page > len(doc):
                    continue
                bucket: list[_RawPageItem] = []
                if i == 0 and start_page > 1:
                    front: list[_RawPageItem] = []
                    for p in range(1, start_page):
                        front.extend(all_pages_items[p - 1])
                    if front:
                        chapters_items.append(("Front Matter", front))
                for p in range(start_page, min(end_page, len(doc)) + 1):
                    bucket.extend(all_pages_items[p - 1])
                if bucket:
                    chapters_items.append((ch_title or f"Chapter {len(chapters_items) + 1}", bucket))

        if not chapters_items:
            flat_items = [it for page_its in all_pages_items for it in page_its]
            has_h1 = any(it.block_type == BlockType.HEADING and it.level == 1 for it in flat_items)
            if has_h1 and len(doc) > 1:
                curr_title = "Introduction"
                curr_bucket: list[_RawPageItem] = []
                for it in flat_items:
                    if it.block_type == BlockType.HEADING and it.level == 1 and curr_bucket:
                        chapters_items.append((curr_title, curr_bucket))
                        curr_title = it.source_text[:80]
                        curr_bucket = [it]
                    elif it.block_type == BlockType.HEADING and it.level == 1 and not curr_bucket:
                        curr_title = it.source_text[:80]
                        curr_bucket.append(it)
                    else:
                        curr_bucket.append(it)
                if curr_bucket:
                    chapters_items.append((curr_title, curr_bucket))
            else:
                chunk_size = 10
                for start in range(0, len(all_pages_items), chunk_size):
                    end = min(len(all_pages_items), start + chunk_size)
                    bucket = [it for p_its in all_pages_items[start:end] for it in p_its]
                    if not bucket:
                        continue
                    label = (
                        f"Page {start + 1}"
                        if end - start == 1
                        else f"Pages {start + 1}–{end}"
                    )
                    if len(all_pages_items) <= chunk_size:
                        # Single section: prefer first heading as title if available
                        first_h = next((it.source_text[:80] for it in bucket if it.block_type == BlockType.HEADING), "")
                        label = first_h or title
                    chapters_items.append((label, bucket))

        chapters: list[ChapterMeta] = []
        blocks: list[BookBlock] = []
        for ch_idx, (ch_title, items) in enumerate(chapters_items):
            ch_blocks: list[BookBlock] = []
            for order_idx, it in enumerate(items):
                translatable = it.block_type not in (
                    BlockType.CODE,
                    BlockType.MATH,
                    BlockType.TABLE,
                    BlockType.IMAGE,
                    BlockType.HEADER_FOOTER,
                )
                ch_blocks.append(
                    BookBlock(
                        id=f"{book_id}_c{ch_idx}_b{order_idx}",
                        book_id=book_id,
                        chapter_index=ch_idx,
                        order_index=order_idx,
                        block_type=it.block_type,
                        source_text=it.source_text,
                        html_fragment=it.html_fragment,
                        asset_path=it.asset_path,
                        level=it.level,
                        translatable=translatable,
                        meta_json=json.dumps(it.meta or {}),
                    )
                )
            chapters.append(
                ChapterMeta(
                    book_id=book_id,
                    index=ch_idx,
                    title=ch_title,
                    href="",
                    block_count=len(ch_blocks),
                    translatable_count=sum(1 for b in ch_blocks if b.translatable),
                    translated_count=0,
                )
            )
            blocks.extend(ch_blocks)

        return ParsedBook(title=title, author=author, chapters=chapters, blocks=blocks)
    finally:
        doc.close()
