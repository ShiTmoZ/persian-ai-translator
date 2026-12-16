# EN -> FA QLoRA Fine-Tuning Pipeline (RTX 5060 8GB VRAM)

# راهنمای کامل آموزش اختصاصی مدل ترجمه انگلیسی به فارسی (QLoRA روی کارت RTX 5060 با 8GB VRAM)

This directory contains a complete, production-ready pipeline for preparing English-to-Persian (`EN -> FA`) translation datasets, distilling synthetic high-quality pairs, fine-tuning open-weight LLMs (`Qwen/Qwen2.5-7B-Instruct` or `google/gemma-3-4b-it`) within **8 GB VRAM**, benchmarking against `chrF`, and exporting to **Ollama**.

این پوشه شامل کل چرخه آماده‌سازی دیتاست، تقطیر داده مصنوعی، فاین‌تیون QLoRA در حافظه ۸ گیگابایت، ارزیابی با معیار `chrF` و خروجی گرفتن برای **Ollama** است.

---

## 1. Hardware & Environment / سخت‌افزار و نصب پیش‌نیازها

- **Target GPU**: NVIDIA GeForce RTX 5060 (8 GB VRAM, Blackwell architecture, native `bf16`)
- **OS / Shell**: Windows PowerShell 5.1 (`;` instead of `&&`)
- **Python**: Always use the project virtual environment: `c:\Users\11\Desktop\translate\.venv\Scripts\python.exe`

```powershell
# 1) Install CUDA-enabled PyTorch (Blackwell / RTX 5060 requires CUDA 12.8+)
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu128 torch

# 2) Install fine-tuning & evaluation dependencies
.\.venv\Scripts\python.exe -m pip install -r finetune\requirements-finetune.txt
```

> **نکته:** برای تست خشک (`--dry-run`)، ساخت دیتاست، ارزیابی با fallback پایتون خالص و ساخت `Modelfile` نیازی به دانلود مدل‌های چند گیگابایتی یا نصب `torch`/`bitsandbytes` نیست.

---

## 2. Dataset Preparation / آماده‌سازی و پاک‌سازی دیتاست

`finetune/dataset_builder.py` performs:
1. Imports curated `golden_pairs` from SQLite (`data/translate.db`).
2. Ingests external parallel corpora (TSV or JSONL such as **MIZAN**, **TEP**, **OpenSubtitles**).
3. Normalizes Persian script (`ي` -> `ی`, `ك` -> `ک`, `ى` -> `ی`, ZWNJ / نیم‌فاصله hygiene, whitespace cleanup).
4. Filters misaligned pairs by character/word length ratio and rejects non-Persian or refusal outputs.
5. Deduplicates and tags register (`colloquial`, `literary`, `technical`, `formal`).
6. Outputs ChatML `train.jsonl` and `val.jsonl` aligned with `translator_core/prompts.py`.

```powershell
.\.venv\Scripts\python.exe -m finetune.dataset_builder `
  --db-path data\translate.db `
  --external-corpora data\mizan.tsv data\opensubtitles_en_fa.jsonl `
  --output-dir finetune\data `
  --val-ratio 0.05
```

---

## 3. Synthetic Distillation / تولید دیتاست تقطیری (Distillation)

Use `finetune/distill.py` with `TranslationEngine` (2-pass local Ollama or Cloud API) to generate natural, idiomatic Persian translations with context windows and automatic refusal/quality filtering.

با اسکریپت `distill.py` می‌توانید جملات انگلیسی زیرنویس یا کتاب را با مدل قوی‌تر (مثلاً `qwen3.5:9b`، `translategemma:12b` یا Gemini/OpenAI-compatible) به فارسی طبیعی ترجمه کرده و نمونه‌های باکیفیت را مستقیم وارد دیتاست آموزشی کنید.

```powershell
.\.venv\Scripts\python.exe -m finetune.distill `
  --input data\movie_lines.txt `
  --output finetune\data\distilled.jsonl `
  --domain subtitle `
  --register colloquial `
  --two-pass
```

---

## 4. QLoRA Training (RTX 5060 8GB Preset) / آموزش QLoRA روی ۸ گیگابایت VRAM

Config file: [`finetune/configs/rtx5060_8gb.yaml`](configs/rtx5060_8gb.yaml)

Key 8GB VRAM safeguards:
- **4-bit NF4 + Double Quantization** (`bnb_4bit_compute_dtype: bfloat16`)
- **LoRA `r=16`, `lora_alpha=32`** on attention + MLP projections (`q, k, v, o, gate, up, down`)
- **`per_device_train_batch_size: 1`**, **`gradient_accumulation_steps: 8`**
- **`gradient_checkpointing: true`**, **`optim: paged_adamw_8bit`**
- **`max_seq_length: 1024`**, **`bf16: true`**

First run `--dry-run` to validate config, dataset schema, and VRAM budget without downloading weights:

```powershell
.\.venv\Scripts\python.exe -m finetune.train_qlora `
  --config finetune\configs\rtx5060_8gb.yaml `
  --dry-run
```

Then run full training (using `Qwen/Qwen2.5-7B-Instruct` or `google/gemma-3-4b-it`):

```powershell
.\.venv\Scripts\python.exe -m finetune.train_qlora `
  --config finetune\configs\rtx5060_8gb.yaml `
  --model Qwen/Qwen2.5-7B-Instruct
```

---

## 5. Evaluation (`chrF` & Refusal Rate) / ارزیابی کیفیت ترجمه

`finetune/eval_samples.jsonl` includes curated test cases across four categories:
- `colloquial` (محاوره و زیرنویس فیلم)
- `idioms` (اصطلاحات و کنایه‌های روزمره)
- `literary` (نثر ادبی و کتاب)
- `technical` (متون فنی و مهندسی)

Run evaluation across one or more Ollama models (falls back to pure-Python `chrF` if `sacrebleu` is not installed):

```powershell
.\.venv\Scripts\python.exe -m finetune.evaluate `
  --samples finetune\eval_samples.jsonl `
  --models qwen2.5:7b-instruct-q4_K_M aya-expanse:8b `
  --output finetune\outputs\eval_report.json
```

Optional LLM-as-a-judge scoring:

```powershell
.\.venv\Scripts\python.exe -m finetune.evaluate `
  --models qwen2.5:7b-instruct-q4_K_M `
  --judge-model qwen2.5:14b
```

---

## 6. Export to Ollama / خروجی برای Ollama

Generate an Ollama `Modelfile` using either a merged GGUF file (`--gguf`) or a LoRA adapter (`--adapter` + `--base-model`):

```powershell
# Option A: LoRA adapter export
.\.venv\Scripts\python.exe -m finetune.export_ollama `
  --model-name en-fa-qwen25 `
  --base-model qwen2.5:7b-instruct-q4_K_M `
  --adapter finetune\outputs\en-fa-qlora `
  --output finetune\outputs\Modelfile

# Option B: Merged GGUF export + automatic `ollama create`
.\.venv\Scripts\python.exe -m finetune.export_ollama `
  --model-name en-fa-translator `
  --gguf finetune\outputs\en-fa-qwen25-Q4_K_M.gguf `
  --family qwen `
  --output finetune\outputs\Modelfile `
  --create
```
