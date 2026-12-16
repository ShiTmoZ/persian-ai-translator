"""Dataset builder for EN->FA QLoRA fine-tuning.

Imports curated `golden_pairs` from SQLite (`data/translate.db`), ingests external
parallel corpora (TSV / JSONL such as MIZAN, TEP, OpenSubtitles), normalizes Persian
script (Arabic ي/ك -> Persian ی/ک, ZWNJ hygiene), filters misaligned pairs by length
ratio and quality checks, deduplicates, tags register, and emits ChatML `train.jsonl`
and `val.jsonl` aligned with `translator_core/prompts.py`.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import re
import sqlite3
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

logger = logging.getLogger(__name__)

# Unicode constants for Persian normalization
_ARABIC_TO_PERSIAN_CHAR_MAP = str.maketrans(
    {
        "\u064a": "\u06cc",  # Arabic ي -> Persian ی
        "\u0649": "\u06cc",  # Arabic ى (alef maksura) -> Persian ی
        "\u0643": "\u06a9",  # Arabic ك -> Persian ک
        "\u06aa": "\u06a9",  # Swash kaf -> Persian ک
        "\u0671": "\u0627",  # Alef wasla -> ا
        "\u0660": "\u06f0",  # Arabic-Indic digits -> Extended Arabic-Indic (Persian)
        "\u0661": "\u06f1",
        "\u0662": "\u06f2",
        "\u0663": "\u06f3",
        "\u0664": "\u06f4",
        "\u0665": "\u06f5",
        "\u0666": "\u06f6",
        "\u0667": "\u06f7",
        "\u0668": "\u06f8",
        "\u0669": "\u06f9",
    }
)

_ASCII_TO_PERSIAN_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")

# Invisible formatting chars to strip (preserving \u200c ZWNJ for Persian)
_STRIP_INVISIBLE_RE = re.compile(r"[\u200b\u200d\u200e\u200f\u202a-\u202e\ufeff\u00ad]")
_MULTI_ZWNJ_RE = re.compile(r"\u200c{2,}")
_ZWNJ_AROUND_SPACE_RE = re.compile(r"[ \t]*\u200c[ \t]+|[ \t]+\u200c[ \t]*")
_ZWNJ_EDGE_RE = re.compile(r"^\u200c+|\u200c+$")
_ZWNJ_PUNCT_BEFORE_RE = re.compile(r"([.,!?;:()\[\]{}«»\"'،؛؟…\-–—/\\])\u200c+")
_ZWNJ_PUNCT_AFTER_RE = re.compile(r"\u200c+([.,!?;:()\[\]{}«»\"'،؛؟…\-–—/\\])")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

_PERSIAN_LETTER_RE = re.compile(r"[\u0600-\u06FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")

# Refusal / boilerplate patterns to exclude from training data
REFUSAL_PATTERNS = (
    re.compile(r"\b(i cannot|i can't|i am unable to|as an ai|i must decline|against my guidelines)\b", re.I),
    re.compile(r"(متأسفانه نمی‌توانم|متاسفانه نمیتوانم|به‌عنوان یک هوش مصنوعی|به عنوان یک هوش مصنوعی|قادر به ترجمه این متن نیستم)"),
)

VALID_REGISTERS = {"colloquial", "literary", "technical", "formal", "auto"}

_COLLOQUIAL_EN_RE = re.compile(
    r"\b(gonna|wanna|gotta|kinda|sorta|ain't|don't|doesn't|didn't|won't|can't|i'm|you're|we're|they're|it's|that's|what's|yeah|nah|hey|dude|man|bro|c'mon|hang on|no way|screw it)\b",
    re.I,
)
_COLLOQUIAL_FA_RE = re.compile(
    r"(می‌خوام|میخوام|نمی‌خوام|نمیخوام|می‌شه|میشه|نمی‌شه|نمیشه|چطوره|آره|نه بابا|دیگه|واسه|خونه|بیا|بریم|بگو|دارم می‌رم|دارم میرم|یه کم|حالا|مگه)"
)
_TECHNICAL_EN_RE = re.compile(
    r"\b(api|sdk|cpu|gpu|vram|ram|http|https|json|yaml|sql|sqlite|database|algorithm|latency|throughput|compiler|kernel|thread|async|await|docker|kubernetes|tensor|gradient|quantization|transformer|server|endpoint|protocol|encryption|cache)\b",
    re.I,
)
_LITERARY_EN_RE = re.compile(
    r"\b(twilight|solitude|melancholy|whispered|beneath|eternal|horizon|shadows|sorrow|silence|ancient|echoed|destiny|wandered|gazed|trembled)\b",
    re.I,
)

# Register-specific guidance aligned with translator_core/prompts.py
_REGISTER_INSTRUCTIONS = {
    "colloquial": (
        "Use natural, spoken Tehran-standard Persian dialogue (محاوره طبیعی) with idiomatic phrasing "
        "and spoken contractions where appropriate."
    ),
    "literary": (
        "Use rich, evocative, natural literary Persian prose (نثر ادبی روان) preserving rhythm, imagery, "
        "and emotional nuance without literal translationese."
    ),
    "technical": (
        "Use precise, clear Persian technical terminology (زبان فنی دقیق), keeping established acronyms "
        "or technical terms accurate and unambiguous."
    ),
    "formal": (
        "Use clean, polished standard written Persian (فارسی رسمی و معیار)."
    ),
    "auto": (
        "Match the source register naturally (spoken Persian for dialogue, literary prose for fiction, "
        "precise standard Persian for technical or formal text)."
    ),
}

BASE_SYSTEM_PROMPT = (
    "You are an expert English-to-Persian literary and audiovisual translator. "
    "Translate the given English text into natural, idiomatic, accurate Persian (Farsi). "
    "Preserve the exact meaning, subtext, tone, and register without censoring or lecturing. "
    "Output ONLY the Persian translation with zero explanations, notes, or chatter."
)


@dataclass
class ParallelPair:
    """Normalized parallel EN->FA training item with provenance metadata."""

    source_text: str
    target_text: str
    register: str = "auto"
    domain: str = "general"
    source_corpus: str = "external"
    quality: int = 1
    context_before: list[str] = field(default_factory=list)


@dataclass
class BuildStats:
    """Summary counts emitted by the dataset builder."""

    loaded_golden: int = 0
    loaded_external: int = 0
    filtered_empty_or_refusal: int = 0
    filtered_length_ratio: int = 0
    filtered_non_persian: int = 0
    deduplicated_dropped: int = 0
    total_kept: int = 0
    train_count: int = 0
    val_count: int = 0
    register_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_persian(text: str, *, convert_ascii_digits: bool = False) -> str:
    """Normalize Persian script: Arabic ي/ك -> ی/ک, ZWNJ hygiene, whitespace cleanup."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = _STRIP_INVISIBLE_RE.sub("", cleaned)
    cleaned = cleaned.translate(_ARABIC_TO_PERSIAN_CHAR_MAP)
    if convert_ascii_digits:
        cleaned = cleaned.translate(_ASCII_TO_PERSIAN_DIGITS)

    # ZWNJ hygiene: normalize line-by-line to keep multi-line subtitles intact
    lines: list[str] = []
    for raw_line in cleaned.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = _MULTI_ZWNJ_RE.sub("\u200c", raw_line)
        line = _ZWNJ_AROUND_SPACE_RE.sub(" ", line)
        line = _ZWNJ_PUNCT_BEFORE_RE.sub(r"\1", line)
        line = _ZWNJ_PUNCT_AFTER_RE.sub(r"\1", line)
        line = _MULTI_SPACE_RE.sub(" ", line).strip()
        line = _ZWNJ_EDGE_RE.sub("", line)
        lines.append(line)

    result = "\n".join(line for line in lines if line or len(lines) == 1)
    result = _MULTI_NEWLINE_RE.sub("\n\n", result).strip()
    return result


def normalize_english(text: str) -> str:
    """Normalize English source text without altering punctuation or case."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = _STRIP_INVISIBLE_RE.sub("", cleaned)
    cleaned = cleaned.replace("\u200c", " ")
    lines = [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in cleaned.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(ln for ln in lines if ln).strip()


def is_refusal_text(text: str, source_text: str = "") -> bool:
    """Return True if text appears to be an LLM refusal or policy boilerplate."""
    if not text:
        return False
    try:
        from translator_core.refusal import is_refusal

        if is_refusal(text, source_text):
            return True
    except ImportError:
        pass
    return any(pattern.search(text) for pattern in REFUSAL_PATTERNS)


def has_sufficient_persian(text: str, min_persian_ratio: float = 0.25) -> bool:
    """Verify the target contains Persian letters and isn't mostly untranslated English."""
    persian_count = len(_PERSIAN_LETTER_RE.findall(text))
    if persian_count == 0:
        return False
    latin_count = len(_LATIN_LETTER_RE.findall(text))
    total_alpha = persian_count + latin_count
    if total_alpha == 0:
        return False
    return (persian_count / total_alpha) >= min_persian_ratio


def check_length_ratio(
    source_text: str,
    target_text: str,
    *,
    min_char_ratio: float = 0.25,
    max_char_ratio: float = 3.5,
    min_word_ratio: float = 0.25,
    max_word_ratio: float = 3.5,
    min_chars: int = 1,
    max_chars: int = 2500,
) -> bool:
    """Return True if source and target lengths are reasonably aligned."""
    src_len = len(source_text.strip())
    tgt_len = len(target_text.strip())
    if src_len < min_chars or tgt_len < min_chars:
        return False
    if src_len > max_chars or tgt_len > max_chars:
        return False

    char_ratio = tgt_len / max(src_len, 1)
    if char_ratio < min_char_ratio or char_ratio > max_char_ratio:
        return False

    src_words = source_text.split()
    tgt_words = target_text.split()
    # Apply word ratio check for multi-word sentences (>= 4 words) to tolerate short idioms
    if len(src_words) >= 4:
        word_ratio = len(tgt_words) / max(len(src_words), 1)
        if word_ratio < min_word_ratio or word_ratio > max_word_ratio:
            return False

    return True


def tag_register(
    source_text: str,
    target_text: str,
    *,
    hint: str | None = None,
    domain: str = "general",
) -> str:
    """Assign a register tag (`colloquial`, `literary`, `technical`, or `formal`)."""
    if hint:
        norm_hint = hint.strip().lower()
        if norm_hint in VALID_REGISTERS and norm_hint != "auto":
            return norm_hint

    if domain == "subtitle":
        return "colloquial"
    if _TECHNICAL_EN_RE.search(source_text):
        return "technical"
    if _COLLOQUIAL_FA_RE.search(target_text) or _COLLOQUIAL_EN_RE.search(source_text):
        return "colloquial"
    if _LITERARY_EN_RE.search(source_text) or domain == "book":
        return "literary"
    return "formal"


def build_system_prompt(register: str = "auto", domain: str = "general") -> str:
    """Build system prompt aligned with translator_core/prompts.py."""
    try:
        from translator_core.models import Register
        from translator_core.prompts import build_translation_messages

        reg_enum = Register(register) if register in VALID_REGISTERS else Register.AUTO
        msgs = build_translation_messages(
            text="__SAMPLE__",
            model_name="qwen2.5:7b-instruct",
            register=reg_enum,
            domain=domain,
        )
        if msgs and msgs[0].get("role") == "system":
            return msgs[0]["content"]
    except ImportError:
        pass
    reg = register if register in _REGISTER_INSTRUCTIONS else "auto"
    return f"{BASE_SYSTEM_PROMPT}\nRegister guideline ({reg}): {_REGISTER_INSTRUCTIONS[reg]}"


def build_user_prompt(
    source_text: str,
    *,
    register: str = "auto",
    domain: str = "general",
    context_before: Sequence[str] | None = None,
) -> str:
    """Build user prompt matching translator_core/prompts.py structure."""
    try:
        from translator_core.models import Register
        from translator_core.prompts import build_translation_messages

        reg_enum = Register(register) if register in VALID_REGISTERS else Register.AUTO
        msgs = build_translation_messages(
            text=source_text,
            model_name="qwen2.5:7b-instruct",
            register=reg_enum,
            domain=domain,
            context_before=list(context_before) if context_before else None,
        )
        for msg in msgs:
            if msg.get("role") == "user":
                return msg["content"]
    except ImportError:
        pass
    parts: list[str] = [f"[Domain: {domain} | Register: {register}]"]
    if context_before:
        ctx_lines = [line.strip() for line in context_before if line and line.strip()]
        if ctx_lines:
            parts.append("Preceding context (for reference only, do not translate):\n" + "\n".join(ctx_lines))
    parts.append(f"Translate to Persian:\n{source_text}")
    return "\n\n".join(parts)


def pair_to_chatml(pair: ParallelPair) -> dict[str, Any]:
    """Convert a ParallelPair to a ChatML JSONL record."""
    system_prompt = build_system_prompt(pair.register, domain=pair.domain)
    user_prompt = build_user_prompt(
        pair.source_text,
        register=pair.register,
        domain=pair.domain,
        context_before=pair.context_before,
    )
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": pair.target_text},
        ],
        "metadata": {
            "register": pair.register,
            "domain": pair.domain,
            "source_corpus": pair.source_corpus,
            "quality": pair.quality,
        },
    }


def load_golden_pairs_from_db(db_path: str | Path, min_quality: int = 1) -> list[ParallelPair]:
    """Load curated golden_pairs directly from SQLite `data/translate.db`."""
    path = Path(db_path)
    if not path.exists():
        logger.warning("SQLite DB not found at %s; skipping golden_pairs import.", path)
        return []

    pairs: list[ParallelPair] = []
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        table_check = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='golden_pairs'"
        ).fetchone()
        if not table_check:
            logger.warning("Table golden_pairs missing in %s; skipping.", path)
            return []

        rows = conn.execute(
            """
            SELECT source_text, original_translation, edited_translation,
                   domain, register, context_json, quality
            FROM golden_pairs
            WHERE quality >= ?
            ORDER BY id ASC
            """,
            (min_quality,),
        ).fetchall()

        for row in rows:
            target = (row["edited_translation"] or row["original_translation"] or "").strip()
            context_before: list[str] = []
            raw_ctx = row["context_json"]
            if raw_ctx:
                try:
                    parsed = json.loads(raw_ctx)
                    if isinstance(parsed, list):
                        context_before = [str(item) for item in parsed if item]
                except json.JSONDecodeError:
                    context_before = []

            pairs.append(
                ParallelPair(
                    source_text=row["source_text"] or "",
                    target_text=target,
                    register=(row["register"] or "auto").lower(),
                    domain=(row["domain"] or "general").lower(),
                    source_corpus="golden_db",
                    quality=int(row["quality"] or 1) + 10,  # prioritize human-edited pairs on dedup
                    context_before=context_before,
                )
            )
    finally:
        conn.close()
    return pairs


def _extract_pair_from_dict(record: dict[str, Any], corpus_name: str) -> ParallelPair | None:
    """Extract a ParallelPair from varied JSONL/CSV dict schemas (MIZAN, TEP, OpenSubtitles, golden)."""
    if "messages" in record and isinstance(record["messages"], list):
        user_msg = ""
        asst_msg = ""
        for msg in record["messages"]:
            if isinstance(msg, dict):
                if msg.get("role") == "user":
                    user_msg = str(msg.get("content", ""))
                elif msg.get("role") == "assistant":
                    asst_msg = str(msg.get("content", ""))
        if "[Translate to Persian]\n" in user_msg:
            src = user_msg.split("[Translate to Persian]\n", 1)[-1].strip()
        elif "Translate to Persian:\n" in user_msg:
            src = user_msg.split("Translate to Persian:\n", 1)[-1].strip()
        else:
            src = user_msg.strip()
        tgt = asst_msg.strip()
        meta = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        return ParallelPair(
            source_text=src,
            target_text=tgt,
            register=str(meta.get("register", "auto")),
            domain=str(meta.get("domain", "general")),
            source_corpus=corpus_name,
            quality=int(meta.get("quality", 1)),
        )

    src = (
        record.get("source_text")
        or record.get("en")
        or record.get("source")
        or record.get("english")
        or record.get("src")
        or ""
    )
    tgt = (
        record.get("edited_translation")
        or record.get("translated_text")
        or record.get("target_text")
        or record.get("fa")
        or record.get("target")
        or record.get("persian")
        or record.get("tgt")
        or record.get("original_translation")
        or ""
    )
    if not src and not tgt:
        return None

    context_before = record.get("context_before") or record.get("context") or []
    if not isinstance(context_before, list):
        context_before = []

    return ParallelPair(
        source_text=str(src),
        target_text=str(tgt),
        register=str(record.get("register") or "auto"),
        domain=str(record.get("domain") or "general"),
        source_corpus=str(record.get("source_corpus") or corpus_name),
        quality=int(record.get("quality") or 1),
        context_before=[str(c) for c in context_before if c],
    )


def load_external_corpus(path: str | Path, *, default_domain: str = "general") -> list[ParallelPair]:
    """Ingest external TSV or JSONL corpora (MIZAN, TEP, OpenSubtitles, distilled JSONL)."""
    corpus_path = Path(path)
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")

    corpus_name = corpus_path.stem
    pairs: list[ParallelPair] = []
    suffix = corpus_path.suffix.lower()

    if suffix == ".jsonl":
        with corpus_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    pair = _extract_pair_from_dict(obj, corpus_name)
                    if pair is not None:
                        if pair.domain == "general" and default_domain != "general":
                            pair.domain = default_domain
                        pairs.append(pair)
    elif suffix in {".tsv", ".txt", ".csv"}:
        delimiter = "," if suffix == ".csv" else "\t"
        with corpus_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh, delimiter=delimiter)
            header: list[str] | None = None
            for idx, row in enumerate(reader):
                if not row or len(row) < 2:
                    continue
                if idx == 0 and {c.strip().lower() for c in row[:2]} & {"en", "fa", "source", "target", "source_text"}:
                    header = [c.strip().lower() for c in row]
                    continue
                if header:
                    row_dict = {header[i]: row[i] for i in range(min(len(header), len(row)))}
                    pair = _extract_pair_from_dict(row_dict, corpus_name)
                else:
                    pair = ParallelPair(
                        source_text=row[0],
                        target_text=row[1],
                        register=row[2].strip().lower() if len(row) > 2 and row[2].strip() else "auto",
                        domain=default_domain,
                        source_corpus=corpus_name,
                    )
                if pair is not None:
                    pairs.append(pair)
    else:
        raise ValueError(f"Unsupported corpus extension '{suffix}' for {corpus_path}; expected .jsonl, .tsv, .csv, or .txt")

    return pairs


def clean_filter_dedup_pairs(
    raw_pairs: Iterable[ParallelPair],
    *,
    min_char_ratio: float = 0.25,
    max_char_ratio: float = 3.5,
    min_word_ratio: float = 0.25,
    max_word_ratio: float = 3.5,
    convert_ascii_digits: bool = False,
) -> tuple[list[ParallelPair], BuildStats]:
    """Normalize, filter, tag register, and deduplicate parallel pairs."""
    stats = BuildStats()
    best_by_key: dict[str, ParallelPair] = {}

    for raw in raw_pairs:
        if raw.source_corpus == "golden_db":
            stats.loaded_golden += 1
        else:
            stats.loaded_external += 1

        src = normalize_english(raw.source_text)
        tgt = normalize_persian(raw.target_text, convert_ascii_digits=convert_ascii_digits)

        if not src or not tgt or is_refusal_text(tgt, src):
            stats.filtered_empty_or_refusal += 1
            continue

        if not has_sufficient_persian(tgt):
            stats.filtered_non_persian += 1
            continue

        if not check_length_ratio(
            src,
            tgt,
            min_char_ratio=min_char_ratio,
            max_char_ratio=max_char_ratio,
            min_word_ratio=min_word_ratio,
            max_word_ratio=max_word_ratio,
        ):
            stats.filtered_length_ratio += 1
            continue

        tagged_reg = tag_register(src, tgt, hint=raw.register, domain=raw.domain)
        cleaned_pair = ParallelPair(
            source_text=src,
            target_text=tgt,
            register=tagged_reg,
            domain=raw.domain,
            source_corpus=raw.source_corpus,
            quality=raw.quality,
            context_before=[normalize_english(c) for c in raw.context_before if normalize_english(c)],
        )

        dedup_key = f"{src.lower()}\u0000{tgt}"
        existing = best_by_key.get(dedup_key)
        if existing is not None:
            stats.deduplicated_dropped += 1
            if cleaned_pair.quality > existing.quality:
                best_by_key[dedup_key] = cleaned_pair
            continue
        best_by_key[dedup_key] = cleaned_pair

    kept = list(best_by_key.values())
    stats.total_kept = len(kept)
    for item in kept:
        stats.register_counts[item.register] = stats.register_counts.get(item.register, 0) + 1

    return kept, stats


def split_and_export_chatml(
    pairs: Sequence[ParallelPair],
    output_dir: str | Path,
    *,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> tuple[Path, Path, BuildStats]:
    """Shuffle, split into train/val, and write ChatML JSONL files."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_path = out_path / "train.jsonl"
    val_path = out_path / "val.jsonl"

    items = list(pairs)
    rng = random.Random(seed)
    rng.shuffle(items)

    n_total = len(items)
    if n_total <= 1 or val_ratio <= 0.0:
        n_val = 0
    else:
        n_val = max(1, int(round(n_total * val_ratio)))
        if n_val >= n_total:
            n_val = n_total - 1

    val_items = items[:n_val]
    train_items = items[n_val:]

    with train_path.open("w", encoding="utf-8") as fh:
        for pair in train_items:
            fh.write(json.dumps(pair_to_chatml(pair), ensure_ascii=False) + "\n")

    with val_path.open("w", encoding="utf-8") as fh:
        for pair in val_items:
            fh.write(json.dumps(pair_to_chatml(pair), ensure_ascii=False) + "\n")

    stats = BuildStats(
        total_kept=n_total,
        train_count=len(train_items),
        val_count=len(val_items),
    )
    for item in items:
        stats.register_counts[item.register] = stats.register_counts.get(item.register, 0) + 1

    return train_path, val_path, stats


def build_dataset(
    *,
    db_path: str | Path | None = "data/translate.db",
    external_corpora: Sequence[str | Path] = (),
    output_dir: str | Path = "finetune/data",
    min_quality: int = 1,
    val_ratio: float = 0.05,
    seed: int = 42,
    min_char_ratio: float = 0.25,
    max_char_ratio: float = 3.5,
    default_domain: str = "general",
    convert_ascii_digits: bool = False,
) -> BuildStats:
    """End-to-end dataset build from SQLite golden_pairs and external corpora."""
    raw_pairs: list[ParallelPair] = []
    if db_path:
        raw_pairs.extend(load_golden_pairs_from_db(db_path, min_quality=min_quality))

    for corpus in external_corpora:
        raw_pairs.extend(load_external_corpus(corpus, default_domain=default_domain))

    cleaned, stats = clean_filter_dedup_pairs(
        raw_pairs,
        min_char_ratio=min_char_ratio,
        max_char_ratio=max_char_ratio,
        convert_ascii_digits=convert_ascii_digits,
    )
    _, _, split_stats = split_and_export_chatml(
        cleaned,
        output_dir=output_dir,
        val_ratio=val_ratio,
        seed=seed,
    )
    stats.train_count = split_stats.train_count
    stats.val_count = split_stats.val_count
    return stats


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build EN->FA ChatML fine-tuning dataset.")
    parser.add_argument("--db-path", default="data/translate.db", help="Path to SQLite translate.db.")
    parser.add_argument(
        "--external-corpora",
        nargs="*",
        default=[],
        help="External TSV/CSV/JSONL corpora paths (e.g. MIZAN, TEP, OpenSubtitles, distilled.jsonl).",
    )
    parser.add_argument("--output-dir", default="finetune/data", help="Output directory for train.jsonl and val.jsonl.")
    parser.add_argument("--min-quality", type=int, default=1, help="Minimum quality score from golden_pairs.")
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Validation split ratio (0.0 - 0.5).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic shuffle seed.")
    parser.add_argument("--min-char-ratio", type=float, default=0.25, help="Minimum target/source char length ratio.")
    parser.add_argument("--max-char-ratio", type=float, default=3.5, help="Maximum target/source char length ratio.")
    parser.add_argument("--default-domain", default="general", choices=["general", "subtitle", "book"])
    parser.add_argument("--convert-ascii-digits", action="store_true", help="Convert 0-9 to Persian ۰-۹.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    stats = build_dataset(
        db_path=args.db_path,
        external_corpora=args.external_corpora,
        output_dir=args.output_dir,
        min_quality=args.min_quality,
        val_ratio=args.val_ratio,
        seed=args.seed,
        min_char_ratio=args.min_char_ratio,
        max_char_ratio=args.max_char_ratio,
        default_domain=args.default_domain,
        convert_ascii_digits=args.convert_ascii_digits,
    )
    print(json.dumps(stats.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
