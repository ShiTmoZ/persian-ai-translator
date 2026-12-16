# Local-First English-to-Persian AI Translation Suite (`EN → FA`)

یک مجموعه مترجم حرفه‌ای **انگلیسی به فارسی** با تمرکز بر اجرای لوکال (Ollama + RTX 5060 8GB) و پشتیبانی کامل از APIهای ابری و رایگان؛ شامل **کتابخوان و مترجم دوزبانه PDF/EPUB** (الهام‌گرفته از Immersive Translate)، **پلیر مینیمال فیلم با زیرنویس زنده** (مشابه MPV)، **موتور ترجمه مشترک با QA خودکار** و **ابزارهای جراحی و فاین‌تیون مدل**.

---

## Architecture Overview

1. **`core/` (`translator_core`)** — Shared async English-to-Persian translation engine:
   - **6 Providers**: Local `Ollama` (dynamic `/api/tags`, `/api/ps` VRAM monitor, configurable `num_ctx` & `keep_alive`), `OpenAI-Compatible` (OpenRouter / DeepSeek / Groq presets), `Google Gemini`, free `Google Translate` (no API key required), `LibreTranslate` / SimplyTranslate, and `DeepL`.
   - **Genre Profiles & Registers**: 6 genre profiles (`literary_novel`, `academic_paper`, `technical_book`, `nonfiction`, `subtitle_dialogue`, `general`) + 5 registers (`auto`, `colloquial`, `literary`, `technical`, `formal`) + custom style instructions.
   - **Whole-Book Glossary Miner & Curation**: Deterministic whole-book entity/neologism/phrase miner + LLM curation with locked terminology enforcement.
   - **Post-Translation QA & Auto-Repair**: Detects & auto-repairs Greek/Cyrillic/CJK/Devanagari/Thai/Hebrew script leakage (while preserving source math symbols like `α`, `Σ`), glossary violations, runaway context leakage, unsolicited markdown commentary, and Arabic `ي`/`ك` normalization.
   - **Optional 2-Pass Pipeline & Safety**: Draft → Polish chunked batching (prevents Ollama VRAM thrashing), EN/FA refusal detection with uncensored fallback, SQLite WAL caching, and `golden_pairs` user-edit capture.

2. **`books/`** — Immersive Translate-style bilingual book reader & translator (FastAPI + React/TypeScript):
   - Layout-aware `.pdf` (PyMuPDF two-column ordering, cross-page paragraph stitching, code/math/table/image detection) and `.epub` parsing.
   - Interleaved & side-by-side bilingual reading, inline block editing, live batch translation with SSE progress & stop control, and whole-book/chapter glossary drawer.
   - Clean export to **Bilingual / Persian-Only PDF** (headless Microsoft Edge with `--no-pdf-header-footer`, zero browser headers/footers), **EPUB**, and **RTL HTML**.

3. **`player/`** — Minimalist MPV-inspired desktop movie player (PySide6 + `libmpv`):
   - Dual / Persian-only / English / Off RTL subtitle overlay, lookahead translation queue, click-to-explain idiom breakdown, inline subtitle editing, and `.fa.srt` export (`run_player.bat`).

4. **`finetune/` & `finetune/model_surgery/`** — Local GGUF surgery & QLoRA training pipeline:
   - **`prune_gguf.py`**: Pure-Python lossless GGUF v3 surgery — strips unused multimodal Vision tensors (`v.*`/`mm.*`) and slices `token_embd.weight` to keep only English + Persian + math/code tokens (`262,208 → 159,424` vocab), physically eliminating foreign-script leakage while freeing ~1.13 GB VRAM.
   - **`calibration_en_fa.txt`**: Multi-domain EN↔FA calibration corpus for `llama-imatrix` (`IQ4_XS` / `Q4_K_M` mixed precision).
   - **`kaggle_translategemma_bf16_to_iq4xs.ipynb` & `prune_hf_bf16.py`**: Self-contained Kaggle 2×T4 notebook for single-step `BF16 → F16 GGUF → Pruned → imatrix IQ4_XS` quantization.
   - **QLoRA Pipeline (`dataset_builder.py`, `train_qlora.py`, `distill.py`, `evaluate.py`, `export_ollama.py`)**: Converts `golden_pairs` and external EN↔FA corpora into ChatML datasets for 8GB-VRAM QLoRA fine-tuning and `chrF` evaluation.

---

## Real Benchmark: Local GGUF Surgery (`RTX 5060 8GB`, `num_ctx=4096`)

| Model | Disk Size | Vocab Size | Vision Tensors | `ollama ps` GPU Split | Warm Speed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `translategemma:12b` *(Original)* | `8.11 GB` | `262,208` | `439` | `62% GPU / 38% CPU` | `11.40 tok/s` |
| `translategemma-fa-pruned:12b` *(Lossless Pruned)* | **`6.98 GB`** | **`159,424`** | **`0`** | **`77% GPU / 23% CPU`** | **`17.05 tok/s` (+50%)** |
| `translategemma-fa-iq4xs:12b` *(Pruned + imatrix IQ4_XS)* | **`6.23 GB`** | **`159,424`** | **`0`** | **`86% GPU / 14% CPU`** | **`26.37 tok/s` (2.31×)** |

---

## Quick Setup (Windows)

```powershell
# 1. Create Python 3.12 virtual environment and install backend dependencies
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Build the React frontend for the Book Reader
npm --prefix books/frontend install
npm --prefix books/frontend run build

# 3. (Recommended for 8GB GPUs) Enable Flash Attention & 8-bit KV Cache in Ollama, then restart Ollama
setx OLLAMA_FLASH_ATTENTION 1
setx OLLAMA_KV_CACHE_TYPE q8_0
ollama pull translategemma:12b
ollama pull gemma3:12b
```

---

## Running Applications & Tests

- **Book Reader & Translator**: `.\run_books.bat` (opens `http://127.0.0.1:8765`)
- **Movie Player**: `.\run_player.bat` (or `.\.venv\Scripts\python.exe -m player.app`)
- **Full Test Suite (57 tests)**:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  ```
- **CLI Quick Usage**:
  ```powershell
  .\.venv\Scripts\python.exe -m translator_core.cli health
  .\.venv\Scripts\python.exe -m translator_core.cli translate "Don't mess with me, dude." --register colloquial
  .\.venv\Scripts\python.exe -m translator_core.cli subtitle movie.srt -o movie.fa.srt --bilingual
  ```
