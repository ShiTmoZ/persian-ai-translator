# Qalam — Hybrid Local-First AI Translation Studio (`EN → FA`)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Async%20API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + TypeScript](https://img.shields.io/badge/React%2018-TypeScript-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![PySide6 + libmpv](https://img.shields.io/badge/PySide6-libmpv-41CD52?logo=qt&logoColor=white)](https://doc.qt.io/qtforpython-6/)
[![Pytest](https://img.shields.io/badge/Tests-58%20Passing-brightgreen)](https://docs.pytest.org/)

**Qalam** (*قلم*) is a full-stack, local-first **English-to-Persian (`EN → FA`)** literary, technical, and subtitle translation suite. Built around a shared async translation engine (`translator_core`), it unifies an **Immersive-Translate-style bilingual book reader (`books/`)**, an **MPV-inspired desktop subtitle player (`player/`)**, and a **GGUF model-surgery & QLoRA fine-tuning pipeline (`finetune/`)** — supporting zero-cost offline execution on consumer GPUs (8 GB VRAM) alongside seamless cloud API routing.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Clients["User Applications"]
        BUI["Books Web UI (React + TypeScript + Tailwind)"]
        PUI["Desktop Video Player (PySide6 + libmpv)"]
        CLI["CLI Utilities (translator_core.cli)"]
    end

    subgraph Backend["FastAPI & Async Orchestration"]
        API["Books REST + SSE Server (books/backend/api.py)"]
        PAR["Layout-Aware Parsers (PyMuPDF 2-Col / EPUB)"]
        EXP["Clean Exporters (Headless Edge PDF / EPUB / RTL HTML / .fa.srt)"]
    end

    subgraph Core["Shared Core Engine (core/translator_core)"]
        ENG["TranslationEngine (1-Pass / Chunked 2-Pass)"]
        PRM["Genre & Register Prompt Router + <translate_only> Guard"]
        MIN["Whole-Book Term Miner + LLM Glossary Curation"]
        QA["Post-QA & Auto-Repair (Script Purity, Glossary, Runaway Check)"]
        DB[("SQLite WAL: Cache, Glossary, Golden Pairs")]
    end

    subgraph Providers["6 Pluggable Translation Backends"]
        OL["Local Ollama (Dynamic /api/tags & /api/ps VRAM)"]
        GEM["Google Gemini API (Free & Pro Tiers)"]
        OAI["OpenAI-Compatible (OpenRouter / Groq / DeepSeek)"]
        MT["Free MT (Google Translate / LibreTranslate / DeepL)"]
    end

    subgraph Surgery["Model Surgery & Training (finetune/)"]
        PRN["prune_gguf.py (Vision Strip + 262k→159k EN/FA Vocab)"]
        IMA["llama-imatrix + IQ4_XS Quantization"]
        QL["QLoRA 4-bit Training & chrF Evaluation"]
    end

    BUI <-->|REST + SSE| API
    API --> PAR
    API --> EXP
    API --> ENG
    PUI --> ENG
    CLI --> ENG

    ENG --> PRM
    ENG --> MIN
    ENG --> QA
    ENG <--> DB

    ENG --> OL
    ENG --> GEM
    ENG --> OAI
    ENG --> MT

    PRN --> IMA --> OL
    DB -->|golden_pairs| QL --> OL
```

---

## Key Engineering Highlights

### 1. Lossless GGUF v3 Binary Surgery (`finetune/model_surgery/`)
Consumer 8 GB GPUs normally spill 12B models (`8.11 GB`) into system RAM, cutting throughput in half. `prune_gguf.py` performs pure-Python streaming GGUF surgery **without dequantization**:
- **Multimodal Vision Stripping**: Removes 439 unused `v.*` / `mm.*` SigLIP vision tensors and metadata keys (~820 MB saved).
- **EN/FA Vocabulary Pruning**: Slices `Q6_K` `token_embd.weight` rows (`262,208 → 159,424` tokens, TensorCore 64-aligned) and filters BPE merges, keeping English, Persian (`ی`/`ک`/ZWNJ), math symbols, and code tokens while **physically eliminating Cyrillic, CJK, and multi-char Greek leakage**.
- **EN↔FA `imatrix` Quantization**: Calibrates `llama-imatrix` on a multi-domain EN↔FA corpus and quantizes intermediate layers to `IQ4_XS` while retaining embeddings/output in `Q6_K`. Includes a ready-to-run **Kaggle 2×T4 `BF16 → IQ4_XS`** notebook (`kaggle_translategemma_bf16_to_iq4xs.ipynb`).

| Model Variant (`RTX 5060 8GB`, `num_ctx=4096`) | Disk Size | Vocab | Vision Tensors | `ollama ps` GPU | Warm Speed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `translategemma:12b` *(Original)* | `8.11 GB` | `262,208` | `439` | `62% GPU` | `11.40 tok/s` |
| `translategemma-fa-pruned:12b` *(Lossless Pruned)* | **`6.98 GB`** | **`159,424`** | **`0`** | **`77% GPU`** | **`17.05 tok/s` (+50%)** |
| `translategemma-fa-iq4xs:12b` *(Pruned + imatrix IQ4_XS)* | **`6.23 GB`** | **`159,424`** | **`0`** | **`86% GPU`** | **`26.37 tok/s` (2.31×)** |

### 2. Layout-Aware Document Ingestion & Clean Export (`books/`)
- **PDF & EPUB Structural Parsing**: Detects two-column reading order, stitches paragraphs across page breaks, isolates code blocks, equations, tables, and embedded images, and removes running headers/footers.
- **Clean Bilingual / Persian-Only Export**: Generates RTL semantic HTML, EPUB, and print-ready PDF via headless Microsoft Edge (`--no-pdf-header-footer`, zero browser URL footers or duplicate chapter headings).

### 3. Whole-Book Terminology Mining & Deterministic Post-QA (`core/`)
- **Whole-Book Term Miner**: Scans all chapters deterministically for recurring proper nouns, coined neologisms (e.g., *telescreen*, *doublethink*), phrases, and acronyms while filtering common English words (including ALL-CAPS function words), then curates canonical Persian equivalents via a compact LLM JSON pass.
- **Post-Translation QA Guardrails**: Automatically detects and repairs foreign-script leakage (Greek/Cyrillic/CJK/Hebrew/Thai/Devanagari while sparing source math symbols like `α`, `Σ`), locked glossary mismatches, runaway context over-translation, unsolicited commentary, and Arabic `ي`/`ك` variants.
- **Context-Overflow Prevention**: Gates context for short headings (`< 35` chars) and wraps target prose in `<translate_only>` tags to prevent chat-model context repetition.

### 4. Hybrid Multi-Provider Routing & Desktop Player (`player/`)
- **6 Backends**: Local `Ollama` (auto-discovery + `/api/ps` VRAM telemetry), `Google Gemini` (with thought-part filtering and 429/503 backoff), `OpenAI-Compatible` (`OpenRouter :free`, `Groq`, `DeepSeek`), free `Google Translate`, `LibreTranslate`, and `DeepL`.
- **MPV Subtitle Player**: PySide6 + `libmpv` video player with dual/FA/EN RTL overlays, lookahead cue pre-translation, click-to-explain idiom breakdown, inline `golden_pairs` editing, and `.fa.srt` export.

---

## Repository Structure

```text
├── core/translator_core/   # Shared async engine, providers, prompts, QA, SQLite WAL storage, CLI
├── books/                  # FastAPI + React/TS bilingual book reader, batch SSE, PDF/EPUB exporters
├── player/                 # PySide6 + libmpv desktop movie player with live subtitle translation
├── finetune/               # QLoRA 4-bit training, distillation, chrF eval, and GGUF model_surgery/
├── run_books.bat           # One-click Windows launcher for Book Reader (http://127.0.0.1:8765)
└── run_player.bat          # One-click Windows launcher for Desktop Movie Player
```

---

## Quick Start (Windows)

```powershell
# 1. Create Python 3.12 virtual environment and install dependencies
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Build the React frontend for the Book Reader
npm --prefix books/frontend install
npm --prefix books/frontend run build

# 3. Optional: Configure local Ollama for 8 GB GPUs, then restart Ollama
setx OLLAMA_FLASH_ATTENTION 1
setx OLLAMA_KV_CACHE_TYPE q8_0
ollama pull translategemma:12b
ollama pull gemma3:12b
```

### Running & Testing

```powershell
# Launch Book Reader & Translator (http://127.0.0.1:8765)
.\run_books.bat

# Launch Desktop Movie Player
.\run_player.bat

# Run full test suite (58 unit & integration tests across core, books, player, finetune)
.\.venv\Scripts\python.exe -m pytest -v
```
