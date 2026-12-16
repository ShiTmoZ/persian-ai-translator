"""Semantic RTL HTML & headless-Edge PDF exporter for bilingual and Persian-only books."""

from __future__ import annotations

import base64
import html
import mimetypes
import os
import shutil
import subprocess
from pathlib import Path
from typing import Literal

from books.backend.models import BlockType, BookBlock, BookMeta, ChapterMeta

_EXPORT_CSS = """\
@page {
  size: A4;
  margin: 18mm 16mm;
}

* {
  box-sizing: border-box;
}

body {
  margin: 0;
  padding: 28px 36px;
  font-family: "Georgia", "Times New Roman", serif;
  color: #1f2937;
  background: #ffffff;
  line-height: 1.7;
  max-width: 840px;
  margin-left: auto;
  margin-right: auto;
}

.book-cover {
  border-bottom: 2px solid #e5e7eb;
  padding-bottom: 18px;
  margin-bottom: 28px;
}

.book-cover h1 {
  margin: 0 0 6px 0;
  font-size: 26px;
  color: #111827;
}

.book-cover .author {
  color: #6b7280;
  font-size: 14px;
}

.chapter {
  margin-bottom: 36px;
  page-break-before: auto;
}

.chapter-title {
  font-size: 20px;
  color: #111827;
  border-bottom: 1px solid #e5e7eb;
  padding-bottom: 6px;
  margin: 24px 0 16px 0;
}

.en-block {
  direction: ltr;
  unicode-bidi: plaintext;
  text-align: left;
  margin: 10px 0 4px 0;
  color: #374151;
}

.en-heading {
  font-weight: 700;
  color: #111827;
  margin-top: 18px;
}

.fa-trans {
  direction: rtl;
  unicode-bidi: plaintext;
  text-align: right;
  font-family: "Vazirmatn", "Tahoma", "Segoe UI", sans-serif;
  line-height: 1.95;
  color: #111827;
  margin: 4px 0 14px 0;
  padding: 8px 12px;
  border-right: 3px solid #7c3aed;
  background: #f8f6ff;
  border-radius: 4px;
}

.fa-trans.fa-heading {
  font-weight: 700;
  font-size: 1.15em;
  background: transparent;
  border-right-width: 4px;
}

.fa-trans.fa-persian-only {
  background: transparent;
  border-right: none;
  padding: 2px 0;
  margin: 8px 0 12px 0;
}

.footnote-block {
  font-size: 0.9em;
  color: #4b5563;
  border-top: 1px dashed #d1d5db;
  padding-top: 6px;
}

pre, .code-block {
  direction: ltr;
  unicode-bidi: isolate;
  text-align: left;
  background: #f3f4f6;
  border: 1px solid #e5e7eb;
  border-radius: 6px;
  padding: 10px 14px;
  font-family: "Cascadia Code", "Consolas", "Courier New", monospace;
  font-size: 12.5px;
  line-height: 1.5;
  overflow-x: auto;
  white-space: pre-wrap;
  word-break: break-word;
  margin: 12px 0;
}

.math-block {
  direction: ltr;
  unicode-bidi: isolate;
  text-align: center;
  font-family: "Cambria Math", "Times New Roman", serif;
  background: #f9fafb;
  border: 1px solid #e5e7eb;
  border-radius: 6px;
  padding: 10px 14px;
  margin: 12px 0;
}

.table-wrap {
  direction: ltr;
  overflow-x: auto;
  margin: 14px 0;
}

.table-wrap table {
  border-collapse: collapse;
  width: 100%;
  font-size: 13px;
}

.table-wrap th, .table-wrap td {
  border: 1px solid #d1d5db;
  padding: 6px 8px;
  text-align: left;
}

.table-wrap th {
  background: #f3f4f6;
  font-weight: 600;
}

.figure-block {
  text-align: center;
  margin: 16px 0;
  page-break-inside: avoid;
}

.figure-block img {
  max-width: 100%;
  max-height: 420px;
  height: auto;
  border-radius: 4px;
}

.figure-caption {
  font-size: 12px;
  color: #6b7280;
  margin-top: 4px;
}

@media print {
  @page {
    margin: 16mm 14mm;
  }
  body {
    padding: 0;
    max-width: none;
  }
}
"""


def _embed_image_data_uri(assets_dir: Path, rel_path: str) -> str:
    if not rel_path:
        return ""
    if rel_path.startswith(("http://", "https://", "data:")):
        return rel_path
    target = (assets_dir / rel_path).resolve()
    try:
        target.relative_to(assets_dir.resolve())
    except ValueError:
        return ""
    if not target.is_file():
        return ""
    mime, _ = mimetypes.guess_type(str(target))
    mime = mime or "image/png"
    b64 = base64.b64encode(target.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def generate_export_html(
    book: BookMeta,
    chapters_with_blocks: list[tuple[ChapterMeta, list[BookBlock]]],
    assets_dir: str | Path,
    mode: Literal["bilingual", "persian"] = "bilingual",
) -> str:
    """Build a self-contained semantic HTML document with RTL Persian typography."""
    assets_root = Path(assets_dir)
    body_dir = "rtl" if mode == "persian" else "ltr"

    parts: list[str] = [
        "<!DOCTYPE html>",
        f'<html lang="{"fa" if mode == "persian" else "en"}" dir="{body_dir}">',
        "<head>",
        '<meta charset="utf-8" />',
        f"<title>{html.escape(book.title)}</title>",
        f"<style>{_EXPORT_CSS}</style>",
        "</head>",
        "<body>",
        '<header class="book-cover">',
        f"<h1>{html.escape(book.title)}</h1>",
    ]
    if book.author:
        parts.append(f'<div class="author">{html.escape(book.author)}</div>')
    parts.append("</header>")

    for ch_meta, blocks in chapters_with_blocks:
        parts.append('<section class="chapter">')
        first_content_blk = next(
            (b for b in blocks if b.block_type != BlockType.HEADER_FOOTER),
            None,
        )
        skip_chapter_title = (
            first_content_blk is not None
            and first_content_blk.block_type == BlockType.HEADING
            and " ".join(first_content_blk.source_text.split()).lower()
            == " ".join(ch_meta.title.split()).lower()
        )
        if not skip_chapter_title:
            parts.append(f'<h2 class="chapter-title">{html.escape(ch_meta.title)}</h2>')

        for blk in blocks:
            if blk.block_type == BlockType.HEADER_FOOTER:
                continue

            if blk.block_type == BlockType.CODE:
                parts.append(f'<pre class="code-block" dir="ltr"><code>{html.escape(blk.source_text)}</code></pre>')
                continue

            if blk.block_type == BlockType.MATH:
                parts.append(f'<div class="math-block" dir="ltr">{html.escape(blk.source_text)}</div>')
                continue

            if blk.block_type == BlockType.TABLE:
                table_html = blk.html_fragment if "<table" in blk.html_fragment.lower() else f"<pre>{html.escape(blk.source_text)}</pre>"
                parts.append(f'<div class="table-wrap" dir="ltr">{table_html}</div>')
                continue

            if blk.block_type == BlockType.IMAGE:
                data_uri = _embed_image_data_uri(assets_root, blk.asset_path)
                if data_uri:
                    parts.append('<figure class="figure-block">')
                    parts.append(f'<img src="{data_uri}" alt="{html.escape(blk.source_text)}" />')
                    if blk.source_text and blk.source_text != "[Image]":
                        parts.append(f'<figcaption class="figure-caption">{html.escape(blk.source_text)}</figcaption>')
                    parts.append("</figure>")
                elif blk.source_text:
                    parts.append(f'<div class="figure-caption">[{html.escape(blk.source_text)}]</div>')
                continue

            src_esc = html.escape(blk.source_text)
            fa_esc = html.escape(blk.translated_text.strip()) if blk.translated_text.strip() else ""
            is_heading = blk.block_type == BlockType.HEADING
            is_footnote = blk.block_type == BlockType.FOOTNOTE

            if mode == "bilingual":
                if is_heading:
                    lvl = max(2, min(6, (blk.level or 1) + 1))
                    parts.append(f'<h{lvl} class="en-block en-heading" dir="ltr">{src_esc}</h{lvl}>')
                    if fa_esc:
                        parts.append(f'<h{lvl} class="fa-trans fa-heading" dir="rtl" lang="fa">{fa_esc}</h{lvl}>')
                else:
                    fn_cls = " footnote-block" if is_footnote else ""
                    parts.append(f'<p class="en-block{fn_cls}" dir="ltr">{src_esc}</p>')
                    if fa_esc:
                        parts.append(f'<p class="fa-trans{fn_cls}" dir="rtl" lang="fa">{fa_esc}</p>')
            else:
                text_out = fa_esc or src_esc
                dir_attr = "rtl" if fa_esc else "ltr"
                lang_attr = "fa" if fa_esc else "en"
                if is_heading:
                    lvl = max(2, min(6, (blk.level or 1) + 1))
                    cls = "fa-trans fa-heading fa-persian-only" if fa_esc else "en-block en-heading"
                    parts.append(f'<h{lvl} class="{cls}" dir="{dir_attr}" lang="{lang_attr}">{text_out}</h{lvl}>')
                else:
                    fn_cls = " footnote-block" if is_footnote else ""
                    cls = f"fa-trans fa-persian-only{fn_cls}" if fa_esc else f"en-block{fn_cls}"
                    parts.append(f'<p class="{cls}" dir="{dir_attr}" lang="{lang_attr}">{text_out}</p>')

        parts.append("</section>")

    parts.extend(["</body>", "</html>"])
    return "\n".join(parts)


def find_msedge() -> str | None:
    """Locate Microsoft Edge executable on Windows (PATH or standard install locations)."""
    for name in ("msedge", "msedge.exe", "microsoft-edge"):
        found = shutil.which(name)
        if found:
            return found

    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def export_html(
    book: BookMeta,
    chapters_with_blocks: list[tuple[ChapterMeta, list[BookBlock]]],
    assets_dir: str | Path,
    output_path: str | Path,
    mode: Literal["bilingual", "persian"] = "bilingual",
) -> Path:
    """Write exported RTL semantic HTML to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    html_content = generate_export_html(book, chapters_with_blocks, assets_dir, mode=mode)
    out.write_text(html_content, encoding="utf-8")
    return out


def export_pdf(
    book: BookMeta,
    chapters_with_blocks: list[tuple[ChapterMeta, list[BookBlock]]],
    assets_dir: str | Path,
    output_pdf_path: str | Path,
    mode: Literal["bilingual", "persian"] = "bilingual",
    msedge_path: str | None = None,
) -> tuple[Path, Literal["pdf", "html"]]:
    """Export to PDF via headless Microsoft Edge, falling back cleanly to HTML if unavailable."""
    pdf_path = Path(output_pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    html_path = pdf_path.with_suffix(".html")
    export_html(book, chapters_with_blocks, assets_dir, html_path, mode=mode)

    edge_exe = msedge_path if msedge_path is not None else find_msedge()
    if not edge_exe:
        return html_path, "html"

    cmd = [
        edge_exe,
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        "--print-to-pdf-no-header",
        f"--print-to-pdf={pdf_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        if proc.returncode == 0 and pdf_path.is_file() and pdf_path.stat().st_size > 0:
            return pdf_path, "pdf"
    except Exception:
        pass

    return html_path, "html"
