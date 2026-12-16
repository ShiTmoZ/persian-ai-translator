"""Synthetic EN->FA distillation CLI using translator_core.engine.TranslationEngine.

Supports 2-pass local Ollama distillation or Cloud API providers (OpenAI-compatible / Gemini),
with refusal filtering, Persian normalization, and length-ratio quality checks.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from finetune.dataset_builder import (
    ParallelPair,
    check_length_ratio,
    has_sufficient_persian,
    is_refusal_text,
    normalize_english,
    normalize_persian,
    pair_to_chatml,
    tag_register,
)

logger = logging.getLogger(__name__)

_CHATTER_PREFIX_RE = re.compile(
    r"^(?:translation|persian translation|here is the translation|ترجمه|ترجمه فارسی)\s*[:：\-]\s*",
    re.I,
)


@dataclass
class DistillItem:
    """Single source text item queued for distillation."""

    source_text: str
    register: str = "auto"
    domain: str = "general"
    context_before: list[str] | None = None


@dataclass
class DistillStats:
    """Distillation run summary statistics."""

    total_inputs: int = 0
    skipped_existing: int = 0
    succeeded: int = 0
    filtered_refusal: int = 0
    filtered_quality: int = 0
    failed_errors: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def load_distill_inputs(
    input_path: str | Path,
    *,
    default_domain: str = "general",
    default_register: str = "auto",
    context_window: int = 3,
    limit: int | None = None,
) -> list[DistillItem]:
    """Load English source items from .txt, .jsonl, or subtitle files (.srt/.ass/.vtt)."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    items: list[DistillItem] = []

    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                obj = json.loads(raw)
                if not isinstance(obj, dict):
                    continue
                text = normalize_english(
                    str(obj.get("source_text") or obj.get("text") or obj.get("en") or obj.get("source") or "")
                )
                if not text:
                    continue
                ctx = obj.get("context_before")
                ctx_list = [str(c) for c in ctx if c] if isinstance(ctx, list) else []
                items.append(
                    DistillItem(
                        source_text=text,
                        register=str(obj.get("register") or default_register),
                        domain=str(obj.get("domain") or default_domain),
                        context_before=ctx_list,
                    )
                )
    elif suffix in {".srt", ".ass", ".ssa", ".vtt"}:
        from translator_core.subtitles import load_subtitle_file

        cues = load_subtitle_file(str(path))
        history: list[str] = []
        for cue in cues:
            text = normalize_english(cue.text)
            if not text:
                continue
            ctx = history[-context_window:] if context_window > 0 else []
            items.append(
                DistillItem(
                    source_text=text,
                    register=default_register if default_register != "auto" else "colloquial",
                    domain="subtitle",
                    context_before=ctx,
                )
            )
            history.append(text)
    else:
        history = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                text = normalize_english(line)
                if not text:
                    continue
                ctx = history[-context_window:] if context_window > 0 else []
                items.append(
                    DistillItem(
                        source_text=text,
                        register=default_register,
                        domain=default_domain,
                        context_before=ctx,
                    )
                )
                history.append(text)

    if limit is not None and limit > 0:
        return items[:limit]
    return items


def strip_trivial_chatter(text: str) -> str:
    """Remove common single-line translation label prefixes if emitted."""
    cleaned = text.strip()
    cleaned = _CHATTER_PREFIX_RE.sub("", cleaned)
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'", "«", "»"}:
        if not (cleaned[0] == "«" and cleaned[-1] == "»"):
            cleaned = cleaned[1:-1].strip()
    return cleaned.strip()


def validate_distilled_pair(source_text: str, raw_translation: str) -> tuple[bool, str, str]:
    """Normalize and validate a distilled translation.

    Returns (is_valid, cleaned_translation, rejection_reason).
    """
    cleaned = normalize_persian(strip_trivial_chatter(raw_translation))
    if not cleaned:
        return False, "", "empty"
    if is_refusal_text(cleaned, source_text):
        return False, cleaned, "refusal"
    if not has_sufficient_persian(cleaned):
        return False, cleaned, "non_persian"
    if not check_length_ratio(source_text, cleaned):
        return False, cleaned, "length_ratio"
    return True, cleaned, ""


def _load_existing_sources(output_path: Path) -> set[str]:
    existing: set[str] = set()
    if not output_path.exists():
        return existing
    with output_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            src = obj.get("source_text")
            if not src and isinstance(obj.get("messages"), list):
                for msg in obj["messages"]:
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        content = str(msg.get("content", ""))
                        if "[Translate to Persian]\n" in content:
                            src = content.split("[Translate to Persian]\n", 1)[-1].strip()
                        elif "Translate to Persian:\n" in content:
                            src = content.split("Translate to Persian:\n", 1)[-1].strip()
                        else:
                            src = content.strip()
                        break
            if src:
                existing.add(normalize_english(str(src)).lower())
    return existing


async def distill_items(
    items: Sequence[DistillItem],
    *,
    engine: Any,
    output_path: str | Path,
    two_pass: bool = True,
    max_concurrency: int = 2,
    resume: bool = True,
    emit_chatml: bool = False,
) -> DistillStats:
    """Translate items with TranslationEngine, filter refusals/low quality, and save JSONL."""
    from translator_core.models import Register, TranslationRequest

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    stats = DistillStats(total_inputs=len(items))
    seen_sources = _load_existing_sources(out_file) if resume else set()
    semaphore = asyncio.Semaphore(max(1, max_concurrency))
    write_lock = asyncio.Lock()

    mode = "a" if (resume and out_file.exists()) else "w"
    fh = out_file.open(mode, encoding="utf-8")
    try:

        async def _process(item: DistillItem) -> None:
            key = item.source_text.lower()
            if key in seen_sources:
                stats.skipped_existing += 1
                return

            try:
                reg_enum = Register(item.register.lower())
            except ValueError:
                reg_enum = Register.AUTO

            req = TranslationRequest(
                text=item.source_text,
                project_id="distill",
                domain=item.domain if item.domain in {"subtitle", "book", "general"} else "general",
                context_before=item.context_before or [],
                register=reg_enum,
                two_pass=two_pass,
                force_refresh=True,
            )

            async with semaphore:
                try:
                    result = await engine.translate(req)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Distillation error for %r: %s", item.source_text[:60], exc)
                    stats.failed_errors += 1
                    return

            ok, cleaned, reason = validate_distilled_pair(item.source_text, result.translated_text)
            if not ok:
                if reason == "refusal":
                    stats.filtered_refusal += 1
                else:
                    stats.filtered_quality += 1
                return

            detected_reg = getattr(result.detected_register, "value", str(result.detected_register))
            final_reg = tag_register(
                item.source_text,
                cleaned,
                hint=detected_reg if detected_reg != "auto" else item.register,
                domain=req.domain,
            )

            if emit_chatml:
                record = pair_to_chatml(
                    ParallelPair(
                        source_text=item.source_text,
                        target_text=cleaned,
                        register=final_reg,
                        domain=req.domain,
                        source_corpus="distilled",
                        quality=2 if result.two_pass_used else 1,
                        context_before=item.context_before or [],
                    )
                )
            else:
                record = {
                    "source_text": item.source_text,
                    "translated_text": cleaned,
                    "register": final_reg,
                    "domain": req.domain,
                    "context_before": item.context_before or [],
                    "model_used": result.model_used,
                    "two_pass_used": result.two_pass_used,
                    "quality": 2 if result.two_pass_used else 1,
                }

            async with write_lock:
                seen_sources.add(key)
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                fh.flush()
                stats.succeeded += 1

        await asyncio.gather(*(_process(item) for item in items))
    finally:
        fh.close()

    return stats


def build_engine_from_args(args: argparse.Namespace) -> Any:
    """Construct a TranslationEngine configured from CLI options."""
    from translator_core.engine import TranslationEngine
    from translator_core.models import ProviderType, Register, TranslationConfig

    provider = ProviderType(args.provider)
    try:
        register = Register(args.register)
    except ValueError:
        register = Register.AUTO

    cfg_kwargs: dict[str, Any] = {
        "provider": provider,
        "ollama_base_url": args.ollama_url,
        "register": register,
        "two_pass": args.two_pass,
        "temperature": args.temperature,
        "db_path": args.db_path,
    }
    if args.model:
        if provider == ProviderType.OLLAMA:
            cfg_kwargs["primary_model"] = args.model
        elif provider == ProviderType.OPENAI_COMPAT:
            cfg_kwargs["api_model"] = args.model
        elif provider == ProviderType.GEMINI:
            cfg_kwargs["gemini_model"] = args.model
    if args.draft_model:
        cfg_kwargs["draft_model"] = args.draft_model
    if args.api_base_url:
        cfg_kwargs["api_base_url"] = args.api_base_url
    if args.api_key:
        if provider == ProviderType.GEMINI:
            cfg_kwargs["gemini_api_key"] = args.api_key
        else:
            cfg_kwargs["api_key"] = args.api_key

    config = TranslationConfig(**cfg_kwargs)
    return TranslationEngine(config=config)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synthetic EN->FA distillation using TranslationEngine.")
    parser.add_argument("--input", required=True, help="Input .txt, .jsonl, or subtitle file (.srt/.ass/.vtt).")
    parser.add_argument("--output", default="finetune/data/distilled.jsonl", help="Output distilled JSONL path.")
    parser.add_argument("--provider", default="ollama", choices=["ollama", "openai_compat", "gemini"])
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434", help="Ollama base URL.")
    parser.add_argument("--model", default="", help="Override teacher model name.")
    parser.add_argument("--draft-model", default="", help="Optional draft model for 2-pass mode.")
    parser.add_argument("--api-base-url", default="", help="OpenAI-compatible API base URL.")
    parser.add_argument("--api-key", default="", help="Cloud API key (OpenAI-compat or Gemini).")
    parser.add_argument("--domain", default="general", choices=["general", "subtitle", "book"])
    parser.add_argument("--register", default="auto", choices=["auto", "colloquial", "literary", "technical", "formal"])
    parser.add_argument("--two-pass", action="store_true", help="Enable 2-pass Draft -> Polish distillation.")
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--context-window", type=int, default=3)
    parser.add_argument("--max-concurrency", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of lines to distill.")
    parser.add_argument("--no-resume", action="store_true", help="Overwrite existing output instead of resuming.")
    parser.add_argument("--emit-chatml", action="store_true", help="Write ChatML messages directly.")
    parser.add_argument("--db-path", default="data/translate.db", help="SQLite DB path for TranslationEngine.")
    return parser.parse_args(argv)


async def _async_main(args: argparse.Namespace) -> DistillStats:
    items = load_distill_inputs(
        args.input,
        default_domain=args.domain,
        default_register=args.register,
        context_window=args.context_window,
        limit=args.limit,
    )
    engine = build_engine_from_args(args)
    try:
        return await distill_items(
            items,
            engine=engine,
            output_path=args.output,
            two_pass=args.two_pass,
            max_concurrency=args.max_concurrency,
            resume=not args.no_resume,
            emit_chatml=args.emit_chatml,
        )
    finally:
        await engine.aclose()


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    stats = asyncio.run(_async_main(args))
    print(json.dumps(stats.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
