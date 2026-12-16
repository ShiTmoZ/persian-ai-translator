"""Tests for rtx5060_8gb.yaml preset validation and train_qlora.py --dry-run."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from finetune.train_qlora import (
    DEFAULT_CONFIG_PATH,
    estimate_vram_budget_gb,
    load_config,
    main as train_main,
    run_dry_run,
    validate_rtx5060_config,
)


def _write_sample_chatml(path: Path, count: int = 3) -> None:
    rows = []
    for idx in range(count):
        rows.append(
            json.dumps(
                {
                    "messages": [
                        {"role": "system", "content": "Translate English to Persian."},
                        {"role": "user", "content": f"[Translate to Persian]\nHello world {idx}!"},
                        {"role": "assistant", "content": f"سلام دنیا {idx}!"},
                    ]
                },
                ensure_ascii=False,
            )
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_rtx5060_8gb_yaml_is_valid_and_fits_vram() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    errors = validate_rtx5060_config(cfg)
    assert errors == []

    assert cfg["quantization"]["load_in_4bit"] is True
    assert cfg["quantization"]["bnb_4bit_quant_type"] == "nf4"
    assert cfg["quantization"]["bnb_4bit_use_double_quant"] is True
    assert cfg["lora"]["r"] == 16
    assert cfg["lora"]["lora_alpha"] == 32
    assert cfg["training"]["bf16"] is True
    assert cfg["training"]["per_device_train_batch_size"] == 1
    assert cfg["training"]["gradient_accumulation_steps"] == 8
    assert cfg["training"]["gradient_checkpointing"] is True
    assert cfg["training"]["optim"] == "paged_adamw_8bit"
    assert cfg["training"]["max_seq_length"] == 1024

    presets = cfg["model"]["presets"]
    preset_ids = {v["model_id"] for v in presets.values()}
    assert "Qwen/Qwen2.5-7B-Instruct" in preset_ids
    assert "google/gemma-3-4b-it" in preset_ids

    budget = estimate_vram_budget_gb(cfg)
    assert budget.fits_budget is True
    assert budget.total_estimated_gb < 8.0


def test_validate_rtx5060_config_rejects_unsafe_settings() -> None:
    base = load_config(DEFAULT_CONFIG_PATH)
    bad = copy.deepcopy(base)
    bad["quantization"]["load_in_4bit"] = False
    bad["training"]["bf16"] = False
    bad["training"]["gradient_checkpointing"] = False
    bad["training"]["optim"] = "adamw_torch"
    bad["training"]["per_device_train_batch_size"] = 8

    errors = validate_rtx5060_config(bad)
    assert len(errors) >= 5


def test_train_qlora_dry_run_cli_succeeds_without_gpu(tmp_path: Path, capsys) -> None:
    train_file = tmp_path / "train.jsonl"
    val_file = tmp_path / "val.jsonl"
    _write_sample_chatml(train_file, count=4)
    _write_sample_chatml(val_file, count=2)

    exit_code = train_main(
        [
            "--config",
            str(DEFAULT_CONFIG_PATH),
            "--train-file",
            str(train_file),
            "--val-file",
            str(val_file),
            "--model",
            "google/gemma-3-4b-it",
            "--dry-run",
        ]
    )
    assert exit_code == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["ok"] is True
    assert captured["train_dataset"]["valid_rows"] == 4
    assert captured["val_dataset"]["valid_rows"] == 2
    assert captured["vram_budget"]["fits_budget"] is True
    assert captured["vram_budget"]["model_id"] == "google/gemma-3-4b-it"


def test_train_qlora_dry_run_fails_on_invalid_chatml_schema(tmp_path: Path) -> None:
    bad_train = tmp_path / "bad_train.jsonl"
    bad_train.write_text('{"messages": [{"role": "user", "content": "only user"}]}\n', encoding="utf-8")

    cfg = load_config(DEFAULT_CONFIG_PATH)
    cfg["training"]["train_file"] = str(bad_train)
    cfg["training"]["val_file"] = str(tmp_path / "missing_val.jsonl")

    report = run_dry_run(cfg)
    assert report["ok"] is False
    assert report["train_dataset"]["invalid_rows"] == 1
