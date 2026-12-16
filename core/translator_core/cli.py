"""CLI entry point for translator_core."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from translator_core.config_store import load_config
from translator_core.engine import TranslationEngine
from translator_core.models import Register, TranslationRequest
from translator_core.subtitles import load_subtitle_file, save_subtitle_file


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="translator-core",
        description="Local-first English-to-Persian translation CLI.",
    )
    parser.add_argument(
        "--config",
        default="data/config.json",
        help="Path to config JSON file (default: data/config.json).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("health", help="Check provider health and installed Ollama models.")

    tr = sub.add_parser("translate", help="Translate an English string into Persian.")
    tr.add_argument("text", help="English text to translate.")
    tr.add_argument("--project", default="default", help="Glossary/cache project id.")
    tr.add_argument(
        "--register",
        choices=[r.value for r in Register],
        default=None,
        help="Target Persian register.",
    )
    tr.add_argument("--two-pass", action="store_true", help="Enable Draft -> Polish 2-pass.")
    tr.add_argument("--model", default=None, help="Override model name.")
    tr.add_argument("--json", action="store_true", help="Print full JSON result.")

    exp = sub.add_parser("explain", help="Explain idioms, literal vs natural translation.")
    exp.add_argument("text", help="English line to analyze.")
    exp.add_argument("--project", default="default", help="Project id.")

    sub_cmd = sub.add_parser("subtitle", help="Translate an .srt/.ass/.vtt subtitle file.")
    sub_cmd.add_argument("input_path", help="Input subtitle file.")
    sub_cmd.add_argument("-o", "--output", required=True, help="Output subtitle file.")
    sub_cmd.add_argument("--project", default="subtitle", help="Project id.")
    sub_cmd.add_argument("--bilingual", action="store_true", help="Keep EN + FA lines.")
    sub_cmd.add_argument(
        "--register",
        choices=[r.value for r in Register],
        default="colloquial",
        help="Subtitle register (default: colloquial).",
    )

    gold = sub.add_parser("export-golden", help="Export golden_pairs table to JSONL.")
    gold.add_argument("output_jsonl", help="Destination JSONL path.")
    gold.add_argument("--min-quality", type=int, default=1, help="Minimum quality filter.")

    return parser


async def _run_async(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    engine = TranslationEngine(cfg)
    try:
        if args.command == "health":
            info = await engine.health_check()
            print(json.dumps(info, ensure_ascii=False, indent=2))
            return 0 if info.get("ok") else 1

        if args.command == "translate":
            req = TranslationRequest(
                text=args.text,
                project_id=args.project,
                register=Register(args.register) if args.register else None,
                two_pass=True if args.two_pass else None,
                model_override=args.model,
            )
            res = await engine.translate(req)
            if args.json:
                print(res.model_dump_json(indent=2))
            else:
                print(res.translated_text)
            return 0

        if args.command == "explain":
            expl = await engine.explain_line(args.text, project_id=args.project)
            print(expl.model_dump_json(indent=2))
            return 0

        if args.command == "subtitle":
            cues = load_subtitle_file(args.input_path)
            pairs = [(cue.index, cue.text) for cue in cues]
            translated = await engine.translate_subtitle_batch(
                pairs,
                project_id=args.project,
                register=Register(args.register),
            )
            for cue in cues:
                if cue.index in translated:
                    cue.translated_text = translated[cue.index].translated_text
            save_subtitle_file(cues, args.output, bilingual=args.bilingual)
            print(f"Saved {len(cues)} cues to {Path(args.output)}")
            return 0

        if args.command == "export-golden":
            count = engine.export_golden_dataset(args.output_jsonl, min_quality=args.min_quality)
            print(f"Exported {count} golden pairs to {args.output_jsonl}")
            return 0
    finally:
        await engine.aclose()
    return 0


def main(argv: list[str] | None = None) -> int:
    """Synchronous CLI wrapper."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = _build_parser()
    args = parser.parse_args(argv)
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
