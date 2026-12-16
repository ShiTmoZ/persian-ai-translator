"""Shared English-to-Persian translation core package."""

from translator_core.config_store import load_config, save_config
from translator_core.engine import TranslationEngine
from translator_core.models import (
    GenreProfile,
    GlossaryEntry,
    LineExplanation,
    ProviderType,
    Register,
    TranslationConfig,
    TranslationRequest,
    TranslationResult,
)
from translator_core.subtitles import (
    SubtitleCue,
    extract_embedded_subtitle,
    load_subtitle_file,
    probe_embedded_subtitles,
    save_subtitle_file,
)

__all__ = [
    "GenreProfile",
    "GlossaryEntry",
    "LineExplanation",
    "ProviderType",
    "Register",
    "SubtitleCue",
    "TranslationConfig",
    "TranslationEngine",
    "TranslationRequest",
    "TranslationResult",
    "extract_embedded_subtitle",
    "load_config",
    "load_subtitle_file",
    "probe_embedded_subtitles",
    "save_config",
    "save_subtitle_file",
]
