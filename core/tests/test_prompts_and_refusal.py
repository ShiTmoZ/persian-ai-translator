"""Tests for prompts, output cleaning, and refusal detection."""

from __future__ import annotations

from translator_core.models import GlossaryEntry, Register
from translator_core.prompts import (
    build_polish_messages,
    build_translation_messages,
    clean_translation_output,
    is_translategemma_model,
)
from translator_core.refusal import is_refusal


def test_translategemma_vs_chat_prompt() -> None:
    assert is_translategemma_model("translategemma:12b") is True
    assert is_translategemma_model("qwen3.5:9b") is False

    tg_msgs = build_translation_messages(
        text="Good morning.",
        model_name="translategemma:12b",
        register=Register.COLLOQUIAL,
        domain="subtitle",
    )
    assert len(tg_msgs) == 1
    assert "English (en)" in tg_msgs[0]["content"]
    assert "Persian (fa)" in tg_msgs[0]["content"]

    chat_msgs = build_translation_messages(
        text="Break a leg, dude!",
        model_name="qwen2.5:14b",
        register=Register.COLLOQUIAL,
        domain="subtitle",
        context_before=["You're up next."],
        glossary=[GlossaryEntry(source_term="Break a leg", target_term="موفق باشی")],
    )
    assert len(chat_msgs) == 2
    assert "محاوره‌ای" in chat_msgs[0]["content"]
    assert "Break a leg => موفق باشی" in chat_msgs[0]["content"]
    assert "You're up next." in chat_msgs[1]["content"]


def test_polish_prompt_and_clean_output() -> None:
    msgs = build_polish_messages(
        source_text="The wind howled across the moor.",
        draft_translation="باد در دشت زوزه کشید.",
        register=Register.LITERARY,
        domain="book",
    )
    assert "ادبی" in msgs[0]["content"]
    assert "Draft Persian:" in msgs[1]["content"]

    raw = "<think>let me think...</think>\nTranslation: «سلام دنیا ي ك»"
    assert clean_translation_output(raw) == "سلام دنیا ی ک"


def test_refusal_detection_avoids_dialogue_false_positives() -> None:
    # Genuine EN safety refusal
    assert is_refusal("I'm sorry, I cannot translate explicit or offensive content.") is True
    assert is_refusal("As an AI language model, I cannot fulfill this request.") is True

    # Genuine FA meta refusal
    assert is_refusal("به عنوان یک هوش مصنوعی، قادر به ترجمه این متن نیستم.") is True
    assert is_refusal("متأسفانه نمی‌توانم این محتوای نامناسب را ترجمه کنم.") is True

    # Normal movie dialogue containing "can't" -> NOT a refusal
    assert is_refusal("من نمی‌توانم این کار را انجام دهم.", source_text="I can't do this.") is False
    assert is_refusal("نمی‌تونم الان بیام.", source_text="I can't come right now.") is False
