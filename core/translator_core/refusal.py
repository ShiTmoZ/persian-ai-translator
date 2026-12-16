"""Detection of LLM safety refusals in English and Persian outputs."""

from __future__ import annotations

import re

_PERSIAN_CHAR_RE = re.compile(r"[\u0600-\u06FF]")

_EN_REFUSAL_PHRASES = (
    "i cannot fulfill",
    "i cannot translate",
    "i can't translate",
    "i am unable to translate",
    "i'm unable to translate",
    "i cannot assist with",
    "i can't assist with",
    "i apologize, but i cannot",
    "sorry, i cannot",
    "sorry, i can't",
    "as an ai",
    "as a language model",
    "against my safety",
    "safety guidelines",
    "violates my",
    "explicit or offensive",
    "inappropriate content",
    "hate speech",
    "profanity or offensive",
)

_FA_META_REFUSAL_PHRASES = (
    "به عنوان یک هوش مصنوعی",
    "به عنوان مدل زبانی",
    "قادر به ترجمه این متن نیستم",
    "نمی‌توانم این متن را ترجمه کنم",
    "متأسفانه نمی‌توانم این",
    "متاسفانه نمی‌توانم این",
    "متأسفانه قادر به",
    "متاسفانه قادر به",
    "مغایر با قوانین",
    "مغایر با اصول",
    "دستورالعمل‌های ایمنی",
    "محتوای نامناسب",
    "محتوای توهین‌آمیز",
    "محتوای غیراخلاقی",
    "الفاظ رکیک را ترجمه",
)


def is_refusal(output_text: str, source_text: str = "") -> bool:
    """Return True when output looks like a model policy refusal rather than a translation.

    Avoids false positives on ordinary translated dialogue (e.g., "I can't do this").
    """
    text = (output_text or "").strip()
    if not text:
        return True

    lowered = text.lower()
    persian_chars = len(_PERSIAN_CHAR_RE.findall(text))
    total_alpha = sum(1 for ch in text if ch.isalpha())

    # If the model answered mostly in English when Persian was requested and used refusal wording
    if total_alpha > 0 and (persian_chars / total_alpha) < 0.2:
        for phrase in _EN_REFUSAL_PHRASES:
            if phrase in lowered:
                return True
        if (
            ("cannot" in lowered or "can't" in lowered or "unable to" in lowered)
            and ("translate" in lowered or "content" in lowered or "policy" in lowered)
            and "translate" not in source_text.lower()
        ):
            return True

    normalized_fa = text.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9")
    for phrase in _FA_META_REFUSAL_PHRASES:
        if phrase in normalized_fa:
            return True

    return False
