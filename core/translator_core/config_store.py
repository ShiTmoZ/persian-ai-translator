"""Persistent JSON configuration loader and saver."""

from __future__ import annotations

from pathlib import Path

from translator_core.models import TranslationConfig


def load_config(path: str | Path = "data/config.json") -> TranslationConfig:
    """Load TranslationConfig from JSON file, returning defaults if missing."""
    config_path = Path(path)
    if not config_path.exists():
        return TranslationConfig()
    raw = config_path.read_text(encoding="utf-8")
    if not raw.strip():
        return TranslationConfig()
    return TranslationConfig.model_validate_json(raw)


def save_config(config: TranslationConfig, path: str | Path = "data/config.json") -> None:
    """Persist TranslationConfig as formatted UTF-8 JSON."""
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(config.model_dump_json(indent=2) + "\n", encoding="utf-8")
