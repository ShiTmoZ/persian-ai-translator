"""QLoRA EN->FA fine-tuning script for NVIDIA RTX 5060 (8GB VRAM, Blackwell, bf16).

Supports:
  --dry-run : Validates YAML config, ChatML train/val JSONL schema, and 8GB VRAM budget
              without downloading multi-GB model weights or requiring GPU packages.
  Full run  : Loads 4-bit NF4 model + PEFT LoRA adapters and runs TRL SFTTrainer.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("finetune/configs/rtx5060_8gb.yaml")
REQUIRED_LORA_MODULES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


@dataclass
class DatasetReport:
    """Validation summary for a ChatML JSONL split."""

    path: str
    exists: bool
    num_rows: int = 0
    valid_rows: int = 0
    invalid_rows: int = 0
    max_estimated_tokens: int = 0
    over_max_seq_rows: int = 0
    errors: list[str] | None = None


@dataclass
class VramBudget:
    """Estimated peak VRAM breakdown in GB for RTX 5060 8GB."""

    model_id: str
    gpu_vram_gb: float
    base_weights_4bit_gb: float
    lora_adapters_bf16_gb: float
    optimizer_paged_8bit_gb: float
    activations_and_overhead_gb: float
    total_estimated_gb: float
    fits_budget: bool


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load YAML QLoRA configuration."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    return data


def apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Return a copy of config with CLI overrides applied."""
    cfg = copy.deepcopy(config)
    if getattr(args, "model", None):
        cfg.setdefault("model", {})["base_model"] = args.model
    if getattr(args, "train_file", None):
        cfg.setdefault("training", {})["train_file"] = args.train_file
    if getattr(args, "val_file", None):
        cfg.setdefault("training", {})["val_file"] = args.val_file
    if getattr(args, "output_dir", None):
        cfg.setdefault("training", {})["output_dir"] = args.output_dir
    if getattr(args, "max_seq_length", None):
        cfg.setdefault("training", {})["max_seq_length"] = args.max_seq_length
    if getattr(args, "epochs", None):
        cfg.setdefault("training", {})["num_train_epochs"] = args.epochs
    return cfg


def validate_rtx5060_config(config: dict[str, Any]) -> list[str]:
    """Validate QLoRA settings and 8GB VRAM safety constraints. Returns list of error messages."""
    errors: list[str] = []
    for section in ("model", "quantization", "lora", "training"):
        if section not in config or not isinstance(config[section], dict):
            errors.append(f"Missing required config section '{section}'.")

    if errors:
        return errors

    model_cfg = config["model"]
    quant_cfg = config["quantization"]
    lora_cfg = config["lora"]
    train_cfg = config["training"]

    if not model_cfg.get("base_model"):
        errors.append("model.base_model must be non-empty.")

    # 4-bit NF4 double quantization checks
    if quant_cfg.get("load_in_4bit") is not True:
        errors.append("quantization.load_in_4bit must be true for 8GB VRAM QLoRA.")
    if str(quant_cfg.get("bnb_4bit_quant_type", "")).lower() != "nf4":
        errors.append("quantization.bnb_4bit_quant_type must be 'nf4'.")
    if quant_cfg.get("bnb_4bit_use_double_quant") is not True:
        errors.append("quantization.bnb_4bit_use_double_quant must be true for 8GB VRAM.")
    if str(quant_cfg.get("bnb_4bit_compute_dtype", "")).lower() not in {"bfloat16", "bf16"}:
        errors.append("quantization.bnb_4bit_compute_dtype must be 'bfloat16' for RTX 5060.")

    # LoRA checks
    r = lora_cfg.get("r", 0)
    alpha = lora_cfg.get("lora_alpha", 0)
    if not isinstance(r, int) or r <= 0 or r > 64:
        errors.append(f"lora.r must be an integer in [1, 64], got {r!r}.")
    if not isinstance(alpha, int) or alpha <= 0:
        errors.append(f"lora.lora_alpha must be a positive integer, got {alpha!r}.")
    target_modules = lora_cfg.get("target_modules", [])
    if not isinstance(target_modules, list) or not target_modules:
        errors.append("lora.target_modules must be a non-empty list.")

    # Training 8GB safety checks
    if train_cfg.get("bf16") is not True:
        errors.append("training.bf16 must be true for RTX 5060 Blackwell.")
    if train_cfg.get("fp16") is True:
        errors.append("training.fp16 must be false when bf16 is enabled.")

    batch_size = train_cfg.get("per_device_train_batch_size", 0)
    if not isinstance(batch_size, int) or batch_size < 1 or batch_size > 2:
        errors.append(f"training.per_device_train_batch_size must be 1 or 2 for 8GB VRAM, got {batch_size!r}.")

    grad_accum = train_cfg.get("gradient_accumulation_steps", 0)
    if not isinstance(grad_accum, int) or grad_accum < 1:
        errors.append(f"training.gradient_accumulation_steps must be >= 1, got {grad_accum!r}.")

    if train_cfg.get("gradient_checkpointing") is not True:
        errors.append("training.gradient_checkpointing must be true to fit within 8GB VRAM.")
    if train_cfg.get("optim") != "paged_adamw_8bit":
        errors.append("training.optim must be 'paged_adamw_8bit' to offload optimizer spikes.")

    max_seq = train_cfg.get("max_seq_length", 0)
    if not isinstance(max_seq, int) or max_seq < 128 or max_seq > 2048:
        errors.append(f"training.max_seq_length must be in [128, 2048] for 8GB VRAM, got {max_seq!r}.")

    return errors


def _estimate_base_4bit_gb(model_id: str, config: dict[str, Any]) -> float:
    presets = config.get("model", {}).get("presets", {})
    if isinstance(presets, dict):
        for preset in presets.values():
            if isinstance(preset, dict) and preset.get("model_id") == model_id:
                val = preset.get("estimated_4bit_weights_gb")
                if isinstance(val, (int, float)):
                    return float(val)
    lowered = model_id.lower()
    if "3b" in lowered or "4b" in lowered:
        return 2.65
    if "7b" in lowered or "8b" in lowered:
        return 4.45
    if "9b" in lowered:
        return 5.4
    if "12b" in lowered or "14b" in lowered:
        return 7.6
    return 4.5


def estimate_vram_budget_gb(config: dict[str, Any]) -> VramBudget:
    """Estimate peak VRAM usage in GB for the configured QLoRA run."""
    model_id = str(config.get("model", {}).get("base_model", "Qwen/Qwen2.5-7B-Instruct"))
    gpu_vram_gb = float(config.get("hardware", {}).get("vram_gb", 8.0))
    train_cfg = config.get("training", {})
    lora_cfg = config.get("lora", {})

    base_4bit_gb = _estimate_base_4bit_gb(model_id, config)
    rank = int(lora_cfg.get("r", 16))
    num_modules = len(lora_cfg.get("target_modules", [])) or 7
    # ~40M trainable params for r=16 across 7 modules on 7B -> ~0.08 GB bf16
    scale = (rank / 16.0) * (num_modules / 7.0) * (base_4bit_gb / 4.35)
    lora_bf16_gb = round(0.09 * max(scale, 0.3), 3)
    optim_8bit_gb = round(0.18 * max(scale, 0.3), 3)

    batch_size = int(train_cfg.get("per_device_train_batch_size", 1))
    max_seq = int(train_cfg.get("max_seq_length", 1024))
    grad_ckpt = bool(train_cfg.get("gradient_checkpointing", True))
    ckpt_factor = 1.0 if grad_ckpt else 2.6
    activations_gb = round((0.85 + 0.55 * batch_size * (max_seq / 1024.0)) * ckpt_factor, 3)

    total = round(base_4bit_gb + lora_bf16_gb + optim_8bit_gb + activations_gb, 3)
    return VramBudget(
        model_id=model_id,
        gpu_vram_gb=gpu_vram_gb,
        base_weights_4bit_gb=base_4bit_gb,
        lora_adapters_bf16_gb=lora_bf16_gb,
        optimizer_paged_8bit_gb=optim_8bit_gb,
        activations_and_overhead_gb=activations_gb,
        total_estimated_gb=total,
        fits_budget=total <= gpu_vram_gb,
    )


def validate_chatml_dataset(path: str | Path, *, max_seq_length: int = 1024, required: bool = True) -> DatasetReport:
    """Validate ChatML JSONL schema (`messages` with system/user/assistant)."""
    file_path = Path(path)
    if not file_path.exists():
        errors = [f"Dataset file not found: {file_path}"] if required else []
        return DatasetReport(path=str(file_path), exists=False, errors=errors)

    errors: list[str] = []
    num_rows = 0
    valid_rows = 0
    invalid_rows = 0
    max_est_tokens = 0
    over_seq = 0

    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            raw = line.strip()
            if not raw:
                continue
            num_rows += 1
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                invalid_rows += 1
                if len(errors) < 10:
                    errors.append(f"Line {line_no}: invalid JSON ({exc})")
                continue

            messages = obj.get("messages") if isinstance(obj, dict) else None
            if not isinstance(messages, list) or len(messages) < 2:
                invalid_rows += 1
                if len(errors) < 10:
                    errors.append(f"Line {line_no}: 'messages' must be a list of >= 2 turns.")
                continue

            roles = [m.get("role") for m in messages if isinstance(m, dict)]
            contents_ok = all(
                isinstance(m, dict) and isinstance(m.get("content"), str) and m["content"].strip()
                for m in messages
            )
            if "user" not in roles or "assistant" not in roles or not contents_ok:
                invalid_rows += 1
                if len(errors) < 10:
                    errors.append(f"Line {line_no}: messages must include non-empty 'user' and 'assistant' turns.")
                continue

            total_chars = sum(len(m["content"]) for m in messages)
            # Bilingual EN+FA UTF-8 text averages ~3.0-3.5 chars per subword token
            est_tokens = max(1, int(total_chars / 3.0) + 24)
            max_est_tokens = max(max_est_tokens, est_tokens)
            if est_tokens > max_seq_length:
                over_seq += 1
            valid_rows += 1

    if required and valid_rows == 0:
        errors.append(f"Dataset {file_path} has 0 valid ChatML rows.")

    return DatasetReport(
        path=str(file_path),
        exists=True,
        num_rows=num_rows,
        valid_rows=valid_rows,
        invalid_rows=invalid_rows,
        max_estimated_tokens=max_est_tokens,
        over_max_seq_rows=over_seq,
        errors=errors,
    )


def run_dry_run(config: dict[str, Any]) -> dict[str, Any]:
    """Execute full offline validation of config, dataset schema, and VRAM budget."""
    config_errors = validate_rtx5060_config(config)
    train_cfg = config.get("training", {})
    max_seq = int(train_cfg.get("max_seq_length", 1024))

    train_report = validate_chatml_dataset(
        train_cfg.get("train_file", "finetune/data/train.jsonl"),
        max_seq_length=max_seq,
        required=True,
    )
    val_report = validate_chatml_dataset(
        train_cfg.get("val_file", "finetune/data/val.jsonl"),
        max_seq_length=max_seq,
        required=False,
    )
    vram = estimate_vram_budget_gb(config)

    all_errors = list(config_errors)
    if train_report.errors:
        all_errors.extend(train_report.errors)
    if val_report.errors:
        all_errors.extend(val_report.errors)
    if not vram.fits_budget:
        all_errors.append(
            f"Estimated peak VRAM {vram.total_estimated_gb} GB exceeds GPU budget {vram.gpu_vram_gb} GB."
        )

    return {
        "ok": len(all_errors) == 0,
        "errors": all_errors,
        "vram_budget": asdict(vram),
        "train_dataset": asdict(train_report),
        "val_dataset": asdict(val_report),
    }


def _fallback_chatml_format(messages: list[dict[str, str]]) -> str:
    parts: list[str] = []
    for msg in messages:
        parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>")
    return "\n".join(parts)


def run_training(config: dict[str, Any]) -> Path:
    """Run full 4-bit QLoRA training with PEFT + TRL SFTTrainer."""
    dry = run_dry_run(config)
    if not dry["ok"]:
        raise RuntimeError("Pre-flight validation failed:\n- " + "\n- ".join(dry["errors"]))

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    model_id = config["model"]["base_model"]
    quant_cfg = config["quantization"]
    lora_cfg = config["lora"]
    train_cfg = config["training"]

    compute_dtype = torch.bfloat16 if str(quant_cfg["bnb_4bit_compute_dtype"]).lower() in {"bfloat16", "bf16"} else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(quant_cfg["load_in_4bit"]),
        bnb_4bit_quant_type=str(quant_cfg["bnb_4bit_quant_type"]),
        bnb_4bit_use_double_quant=bool(quant_cfg["bnb_4bit_use_double_quant"]),
        bnb_4bit_compute_dtype=compute_dtype,
    )

    logger.info("Loading tokenizer and 4-bit base model: %s", model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=bool(train_cfg["gradient_checkpointing"]))

    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        bias=str(lora_cfg.get("bias", "none")),
        task_type=TaskType.CAUSAL_LM,
        target_modules=list(lora_cfg["target_modules"]),
    )
    model = get_peft_model(model, peft_config)

    data_files: dict[str, str] = {"train": str(train_cfg["train_file"])}
    val_path = Path(str(train_cfg.get("val_file", "")))
    has_val = val_path.exists() and val_path.stat().st_size > 0
    if has_val:
        data_files["validation"] = str(val_path)

    raw_ds = load_dataset("json", data_files=data_files)

    def _format_example(example: dict[str, Any]) -> dict[str, str]:
        msgs = example["messages"]
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        else:
            rendered = _fallback_chatml_format(msgs)
        return {"text": rendered}

    formatted_ds = raw_ds.map(_format_example, remove_columns=raw_ds["train"].column_names)

    output_dir = Path(str(train_cfg["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)

    sft_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "bf16": bool(train_cfg["bf16"]),
        "fp16": bool(train_cfg.get("fp16", False)),
        "per_device_train_batch_size": int(train_cfg["per_device_train_batch_size"]),
        "per_device_eval_batch_size": int(train_cfg.get("per_device_eval_batch_size", 1)),
        "gradient_accumulation_steps": int(train_cfg["gradient_accumulation_steps"]),
        "gradient_checkpointing": bool(train_cfg["gradient_checkpointing"]),
        "optim": str(train_cfg["optim"]),
        "num_train_epochs": float(train_cfg.get("num_train_epochs", 3)),
        "learning_rate": float(train_cfg.get("learning_rate", 2e-4)),
        "lr_scheduler_type": str(train_cfg.get("lr_scheduler_type", "cosine")),
        "warmup_ratio": float(train_cfg.get("warmup_ratio", 0.05)),
        "weight_decay": float(train_cfg.get("weight_decay", 0.01)),
        "max_grad_norm": float(train_cfg.get("max_grad_norm", 0.3)),
        "logging_steps": int(train_cfg.get("logging_steps", 10)),
        "save_steps": int(train_cfg.get("save_steps", 100)),
        "save_total_limit": int(train_cfg.get("save_total_limit", 2)),
        "seed": int(train_cfg.get("seed", 42)),
        "max_seq_length": int(train_cfg["max_seq_length"]),
        "dataset_text_field": "text",
        "packing": bool(train_cfg.get("packing", False)),
    }
    if has_val:
        sft_kwargs["eval_strategy"] = "steps"
        sft_kwargs["eval_steps"] = int(train_cfg.get("eval_steps", 100))

    sft_config = SFTConfig(**sft_kwargs)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_config,
        "train_dataset": formatted_ds["train"],
        "eval_dataset": formatted_ds["validation"] if has_val else None,
        "processing_class": tokenizer,
    }
    trainer = SFTTrainer(**trainer_kwargs)
    trainer.train()

    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    logger.info("Saved QLoRA adapter and tokenizer to %s", output_dir)
    return output_dir


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QLoRA EN->FA trainer for RTX 5060 (8GB VRAM).")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to YAML preset config.")
    parser.add_argument("--model", default=None, help="Override base model (e.g. google/gemma-3-4b-it).")
    parser.add_argument("--train-file", default=None, help="Override train ChatML JSONL path.")
    parser.add_argument("--val-file", default=None, help="Override val ChatML JSONL path.")
    parser.add_argument("--output-dir", default=None, help="Override adapter output directory.")
    parser.add_argument("--max-seq-length", type=int, default=None, help="Override max sequence length.")
    parser.add_argument("--epochs", type=float, default=None, help="Override num_train_epochs.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, dataset schema, and 8GB VRAM budget without loading weights.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    config = apply_cli_overrides(load_config(args.config), args)

    if args.dry_run:
        report = run_dry_run(config)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 1

    run_training(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
