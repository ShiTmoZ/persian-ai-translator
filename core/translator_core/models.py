"""Pydantic models and enums for translator_core."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class Register(str, Enum):
    """Target Persian register/tone for translation."""

    AUTO = "auto"
    COLLOQUIAL = "colloquial"
    LITERARY = "literary"
    TECHNICAL = "technical"
    FORMAL = "formal"


class GenreProfile(str, Enum):
    """Document genre / style profile for prompt tailoring."""

    GENERAL = "general"
    LITERARY_NOVEL = "literary_novel"
    ACADEMIC_PAPER = "academic_paper"
    TECHNICAL_BOOK = "technical_book"
    NONFICTION = "nonfiction"
    SUBTITLE_DIALOGUE = "subtitle_dialogue"


class ProviderType(str, Enum):
    """Supported translation backend providers."""

    OLLAMA = "ollama"
    OPENAI_COMPAT = "openai_compat"
    GEMINI = "gemini"
    GOOGLE_TRANSLATE = "google_translate"
    LIBRETRANSLATE = "libretranslate"
    DEEPL = "deepl"


class TranslationConfig(BaseModel):
    """Runtime configuration for TranslationEngine and providers."""

    provider: ProviderType = ProviderType.OLLAMA
    ollama_base_url: str = "http://127.0.0.1:11434"
    primary_model: str = "qwen3.5:9b"
    draft_model: str = "translategemma:12b"
    fast_model: str = "aya-expanse:8b"
    uncensored_model: str = "huihui_ai/qwen2.5-abliterate:14b"
    analysis_model: str = ""
    api_base_url: str = ""
    api_key: str = ""
    api_model: str = ""
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    libretranslate_url: str = "https://libretranslate.com"
    libretranslate_api_key: str = ""
    deepl_api_key: str = ""
    deepl_base_url: str = "https://api-free.deepl.com"
    register: Register = Register.AUTO
    genre_profile: GenreProfile = GenreProfile.GENERAL
    custom_prompt_note: str = ""
    two_pass: bool = False
    enable_uncensored_fallback: bool = True
    enable_post_qa: bool = True
    context_window: int = Field(default=5, ge=0, le=50)
    temperature: float = Field(default=0.25, ge=0.0, le=2.0)
    timeout_seconds: float = Field(default=120.0, gt=0.0)
    ollama_num_ctx: int = Field(default=4096, ge=512, le=32768)
    ollama_keep_alive: str = "15m"
    db_path: str = "data/translate.db"


class TranslationRequest(BaseModel):
    """Input request for translating a single text unit or line."""

    text: str
    project_id: str = "default"
    domain: Literal["subtitle", "book", "general"] = "general"
    context_before: list[str] = Field(default_factory=list)
    context_after: list[str] = Field(default_factory=list)
    register: Register | None = None
    genre_profile: GenreProfile | None = None
    two_pass: bool | None = None
    force_refresh: bool = False
    model_override: str | None = None


class TranslationResult(BaseModel):
    """Output of a translation request."""

    source_text: str
    translated_text: str
    detected_register: Register
    model_used: str
    provider_used: ProviderType
    two_pass_used: bool = False
    draft_text: str | None = None
    used_uncensored_fallback: bool = False
    from_cache: bool = False
    latency_ms: int = 0
    qa_warnings: list[str] = Field(default_factory=list)
    qa_repaired: bool = False


class LineExplanation(BaseModel):
    """Detailed bilingual breakdown of an English line or sentence."""

    source_text: str
    natural_translation: str
    literal_translation: str
    register_note: str
    idioms_and_slang: list[dict[str, str]] = Field(default_factory=list)
    model_used: str


class GlossaryEntry(BaseModel):
    """Project-scoped terminology entry."""

    source_term: str
    target_term: str
    note: str = ""
    project_id: str = "default"
