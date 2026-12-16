"""Generate Ollama Modelfiles for fine-tuned EN->FA GGUF or LoRA adapters and optionally run `ollama create`."""

from __future__ import annotations

import argparse
import logging
import subprocess
from pathlib import Path
from typing import Sequence

from finetune.dataset_builder import build_system_prompt

logger = logging.getLogger(__name__)

FAMILY_STOP_TOKENS: dict[str, list[str]] = {
    "qwen": ["<|im_end|>", "<|endoftext|>"],
    "gemma": ["<end_of_turn>", "<eos>"],
    "llama": ["<|eot_id|>", "<|end_of_text|>"],
}

FAMILY_TEMPLATES: dict[str, str] = {
    "qwen": (
        '{{- if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{- end }}'
        '{{- range .Messages }}'
        '{{- if eq .Role "user" }}<|im_start|>user\n{{ .Content }}<|im_end|>\n'
        '{{- else if eq .Role "assistant" }}<|im_start|>assistant\n{{ .Content }}<|im_end|>\n'
        '{{- end }}'
        '{{- end }}<|im_start|>assistant\n'
    ),
    "gemma": (
        '{{- range $i, $_ := .Messages }}'
        '{{- $last := eq (len (slice $.Messages $i)) 1 }}'
        '{{- if eq .Role "user" }}<start_of_turn>user\n'
        '{{- if and (eq $i 0) $.System }}{{ $.System }}\n\n{{ end }}{{ .Content }}<end_of_turn>\n'
        '{{- else if eq .Role "assistant" }}<start_of_turn>model\n{{ .Content }}'
        '{{- if not $last }}<end_of_turn>\n{{ end }}'
        '{{- end }}'
        '{{- end }}<start_of_turn>model\n'
    ),
}


def detect_model_family(name_or_path: str) -> str:
    """Infer prompt/stop-token family (`qwen`, `gemma`, `llama`) from model identifier."""
    lowered = name_or_path.lower()
    if "gemma" in lowered:
        return "gemma"
    if "llama" in lowered:
        return "llama"
    return "qwen"


def _escape_triple_quotes(text: str) -> str:
    return text.replace('"""', '\\"\\"\\"')


def generate_modelfile_content(
    *,
    gguf_path: str | Path | None = None,
    base_model: str | None = None,
    adapter_path: str | Path | None = None,
    system_prompt: str | None = None,
    register: str = "auto",
    family: str | None = None,
    stop_tokens: Sequence[str] | None = None,
    temperature: float = 0.25,
    top_p: float = 0.9,
    num_ctx: int = 4096,
    include_template: bool = False,
) -> str:
    """Build an Ollama Modelfile supporting either GGUF `FROM` or LoRA `ADAPTER`."""
    if not gguf_path and not base_model:
        raise ValueError("Provide either gguf_path or base_model.")
    if gguf_path and adapter_path:
        raise ValueError("Specify either gguf_path OR (base_model + adapter_path), not both.")
    if adapter_path and not base_model:
        raise ValueError("base_model is required when adapter_path is provided.")

    lines: list[str] = []
    if gguf_path:
        from_target = Path(gguf_path).as_posix()
        lines.append(f"FROM {from_target}")
        inferred_family = family or detect_model_family(str(gguf_path))
    else:
        lines.append(f"FROM {base_model}")
        if adapter_path:
            lines.append(f"ADAPTER {Path(adapter_path).as_posix()}")
        inferred_family = family or detect_model_family(str(base_model))

    prompt_text = system_prompt or build_system_prompt(register)
    lines.append("")
    lines.append(f'SYSTEM """{_escape_triple_quotes(prompt_text)}"""')
    lines.append("")

    if include_template and inferred_family in FAMILY_TEMPLATES:
        lines.append(f'TEMPLATE """{FAMILY_TEMPLATES[inferred_family]}"""')
        lines.append("")

    lines.append(f"PARAMETER temperature {temperature}")
    lines.append(f"PARAMETER top_p {top_p}")
    lines.append(f"PARAMETER num_ctx {num_ctx}")

    resolved_stops = list(stop_tokens) if stop_tokens else FAMILY_STOP_TOKENS.get(inferred_family, FAMILY_STOP_TOKENS["qwen"])
    for token in resolved_stops:
        lines.append(f'PARAMETER stop "{token}"')

    lines.append("")
    return "\n".join(lines)


def write_modelfile(content: str, output_path: str | Path) -> Path:
    """Write Modelfile content to disk."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def run_ollama_create(model_name: str, modelfile_path: str | Path) -> subprocess.CompletedProcess[str]:
    """Execute `ollama create <model_name> -f <modelfile_path>`."""
    cmd = ["ollama", "create", model_name, "-f", str(modelfile_path)]
    logger.info("Running: %s", " ".join(cmd))
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Ollama Modelfile for EN->FA model.")
    parser.add_argument("--model-name", default="en-fa-translator", help="Target Ollama model name for `ollama create`.")
    parser.add_argument("--gguf", default=None, help="Path to merged GGUF weights.")
    parser.add_argument("--base-model", default=None, help="Ollama base model tag when using ADAPTER.")
    parser.add_argument("--adapter", default=None, help="Path to LoRA adapter directory.")
    parser.add_argument("--register", default="auto", choices=["auto", "colloquial", "literary", "technical", "formal"])
    parser.add_argument("--family", default=None, choices=["qwen", "gemma", "llama"], help="Override prompt/stop family.")
    parser.add_argument("--stop-token", action="append", default=None, help="Custom stop token (repeatable).")
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--include-template", action="store_true", help="Include explicit chat TEMPLATE block.")
    parser.add_argument("--output", default="finetune/outputs/Modelfile", help="Output Modelfile path.")
    parser.add_argument("--create", action="store_true", help="Run `ollama create` after generating Modelfile.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    content = generate_modelfile_content(
        gguf_path=args.gguf,
        base_model=args.base_model,
        adapter_path=args.adapter,
        register=args.register,
        family=args.family,
        stop_tokens=args.stop_token,
        temperature=args.temperature,
        top_p=args.top_p,
        num_ctx=args.num_ctx,
        include_template=args.include_template,
    )
    out = write_modelfile(content, args.output)
    print(f"Modelfile written to {out}")
    if args.create:
        proc = run_ollama_create(args.model_name, out)
        if proc.stdout:
            print(proc.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
