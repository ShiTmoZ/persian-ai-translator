"""Prompt builders and output cleaners for EN->FA translation and linguistic analysis."""

from __future__ import annotations

import re

from translator_core.models import GenreProfile, GlossaryEntry, Register

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_TRANSLATE_TAG_RE = re.compile(r"</?(?:translate_only|reference_context)>", re.IGNORECASE)
_PREFIX_RE = re.compile(
    r"^(?:translation|persian translation|repaired persian translation|ترجمه|ترجمه فارسی)\s*[:：]\s*",
    re.IGNORECASE,
)

_REGISTER_GUIDANCE: dict[Register, str] = {
    Register.COLLOQUIAL: (
        "Use natural, modern spoken Tehrani Persian (محاوره‌ای). Use everyday contractions "
        "(e.g., می‌شه، نمی‌دونم، دارم می‌رم، چیه) and idiomatic conversational equivalents "
        "suitable for movie/series dialogue. Preserve emotional intensity, sarcasm, slang, "
        "and profanity faithfully without softening or censoring."
    ),
    Register.LITERARY: (
        "Use rich, evocative literary Persian (ادبی و کتابی) matching the author's prose "
        "cadence, imagery, and metaphors. Keep grammar standard and refined without unnecessary "
        "archaic stiffness."
    ),
    Register.TECHNICAL: (
        "Use clear, precise technical/academic Persian (فنی و تخصصی). Preserve exact "
        "terminology, keep established English technical terms or acronyms alongside Persian "
        "where standard, and never invent awkward literal calques."
    ),
    Register.FORMAL: (
        "Use standard formal written Persian (رسمی و معیار), clear, accurate, and dignified."
    ),
    Register.AUTO: (
        "Match the register of the source text: conversational spoken Persian for dialogue, "
        "literary prose for fiction, technical precision for documentation, and formal "
        "standard Persian for general prose."
    ),
}

_GENRE_GUIDANCE: dict[GenreProfile, str] = {
    GenreProfile.LITERARY_NOVEL: (
        "Genre Profile — Literary Novel: Render narrative prose in expressive, fluid literary Persian "
        "(نثر ادبی پیوسته و روان). Preserve atmosphere, subtext, metaphor, pacing, and character voice; "
        "keep dialogue vivid while keeping narration cohesive and natural."
    ),
    GenreProfile.ACADEMIC_PAPER: (
        "Genre Profile — Academic Paper: Use rigorous, objective scholarly Persian (نگارش علمی و دانشگاهی). "
        "Preserve citations, mathematical variables/Greek symbols present in the source (e.g., α, Σ), "
        "hedging/precision, and established Persian academic equivalents."
    ),
    GenreProfile.TECHNICAL_BOOK: (
        "Genre Profile — Technical Book: Use crisp, unambiguous instructional Persian (متن فنی و آموزشی). "
        "Keep code identifiers, CLI flags, API names, and standard acronyms intact in Latin script, "
        "and translate conceptual explanations clearly without awkward word-for-word calques."
    ),
    GenreProfile.NONFICTION: (
        "Genre Profile — Non-Fiction / History / Essay: Use authoritative, engaging standard Persian "
        "(نثر غیرداستانی دقیق و شیوا). Balance factual accuracy and clarity with smooth editorial flow."
    ),
    GenreProfile.SUBTITLE_DIALOGUE: (
        "Genre Profile — Subtitle Dialogue: Keep lines concise, punchy, and effortless to read on screen, "
        "using natural spoken Persian rhythm and faithful emotional/slang tone."
    ),
    GenreProfile.GENERAL: (
        "Genre Profile — General: Produce clean, natural, idiomatic standard Persian faithful to the source."
    ),
}

_PERSIAN_ORTHOGRAPHY_RULES = (
    "- Persian orthography & script purity: Use standard Persian Yeh (ی) and Kaf (ک) — NEVER Arabic ي or ك — "
    "and proper half-space / نیم‌فاصله (e.g., می‌رود، کتاب‌ها، خانه‌اش).\n"
    "- NEVER output Greek, Cyrillic, Chinese/CJK, Devanagari, Thai, Hebrew, or any foreign script characters "
    "that do NOT appear in the English source text."
)


def is_translategemma_model(model_name: str) -> bool:
    """Return True if the model uses TranslateGemma-style ISO translation prompts."""
    return "translategemma" in model_name.lower()


def normalize_persian_chars(text: str) -> str:
    """Normalize Arabic Yeh/Kaf variants to standard Persian characters."""
    return text.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9")


def clean_translation_output(raw: str) -> str:
    """Strip reasoning tags, delimiter tags, wrapper quotes, and accidental translator prefixes."""
    cleaned = _THINK_BLOCK_RE.sub("", raw or "").strip()
    cleaned = _TRANSLATE_TAG_RE.sub("", cleaned).strip()
    cleaned = _PREFIX_RE.sub("", cleaned).strip()
    if len(cleaned) >= 2 and (
        (cleaned.startswith('"') and cleaned.endswith('"'))
        or (cleaned.startswith("«") and cleaned.endswith("»"))
    ):
        inner = cleaned[1:-1].strip()
        if inner:
            cleaned = inner
    return normalize_persian_chars(cleaned)


def _trim_context_snippets(
    items: list[str] | None,
    *,
    max_chars: int,
    from_end: bool,
) -> str:
    """Collapse and bound surrounding context blocks cleanly at word/sentence boundaries."""
    if not items or max_chars <= 0:
        return ""
    cleaned_items = [" ".join(item.split()) for item in items if item and item.strip()]
    if not cleaned_items:
        return ""
    joined = "\n".join(cleaned_items)
    if len(joined) <= max_chars:
        return joined

    if from_end:
        tail = joined[-max_chars:]
        # Advance to the next whitespace/newline boundary so we don't start mid-word.
        first_sep = -1
        for sep in ("\n", ". ", " "):
            idx = tail.find(sep)
            if idx != -1 and (first_sep == -1 or idx < first_sep):
                first_sep = idx + len(sep)
        if 0 < first_sep < len(tail) - 10:
            tail = tail[first_sep:]
        return tail.strip()

    head = joined[:max_chars]
    last_space = max(head.rfind(" "), head.rfind("\n"))
    if last_space > max_chars // 2:
        head = head[:last_space]
    return head.strip()


def format_glossary_block(glossary: list[GlossaryEntry], source_text: str = "") -> str:
    """Format glossary entries for prompt injection, prioritizing matching terms."""
    if not glossary:
        return ""
    lowered = source_text.lower()
    relevant = [g for g in glossary if not source_text or g.source_term.lower() in lowered]
    if not relevant:
        relevant = glossary[:25]
    lines = ["Mandatory terminology glossary (use these exact Persian equivalents):"]
    for entry in relevant[:40]:
        note_part = f" — {entry.note}" if entry.note else ""
        lines.append(f"- {entry.source_term} => {entry.target_term}{note_part}")
    return "\n".join(lines)


def build_translation_messages(
    *,
    text: str,
    model_name: str,
    register: Register,
    domain: str,
    context_before: list[str] | None = None,
    context_after: list[str] | None = None,
    glossary: list[GlossaryEntry] | None = None,
    genre_profile: GenreProfile = GenreProfile.GENERAL,
    custom_prompt_note: str = "",
) -> list[dict[str, str]]:
    """Build chat messages tailored for either TranslateGemma or general chat LLMs."""
    if is_translategemma_model(model_name):
        glossary_block = format_glossary_block(glossary or [], text)
        extra_notes = [
            "Use standard Persian script only (ی/ک, proper نیم‌فاصله). Never leak Greek, Cyrillic, CJK, or other foreign scripts not present in the source."
        ]
        if genre_profile != GenreProfile.GENERAL:
            extra_notes.append(f"Genre/style: {genre_profile.value}.")
        if register != Register.AUTO:
            extra_notes.append(f"Target tone: {register.value}.")
        if custom_prompt_note.strip():
            extra_notes.append(f"Style note: {custom_prompt_note.strip()}")
        if glossary_block:
            extra_notes.append(glossary_block)
        notes_section = "\n" + "\n".join(extra_notes) + "\n"
        prompt = (
            "You are a professional English (en) to Persian (fa) translator. "
            "Your goal is to accurately convey the meaning and nuances of the original "
            "English text while adhering to Persian grammar, vocabulary, and cultural "
            "sensitivities. Produce only the Persian translation, without any additional "
            "explanations or commentary."
            f"{notes_section}\n"
            f"Please translate the following English (en) text into Persian (fa):\n\n{text}"
        )
        return [{"role": "user", "content": prompt}]

    domain_hint = {
        "subtitle": "Domain: Movie/TV subtitle dialogue. Keep lines concise and natural to read on screen.",
        "book": "Domain: Book prose. Preserve paragraph flow, literary tone, and punctuation.",
        "general": "Domain: General English-to-Persian translation.",
    }.get(domain, "Domain: General English-to-Persian translation.")

    system_parts = [
        "You are an expert English-to-Persian (Farsi) translator.",
        "Translate the user's English text into faithful, natural Persian.",
        _REGISTER_GUIDANCE.get(register, _REGISTER_GUIDANCE[Register.AUTO]),
        _GENRE_GUIDANCE.get(genre_profile, _GENRE_GUIDANCE[GenreProfile.GENERAL]),
        domain_hint,
        "Rules:",
        "- Preserve complete fidelity to meaning, tone, names, numbers, and formatting tags.",
        "- Do NOT omit, censor, soften, or lecture about sensitive, mature, or profane dialogue.",
        "- Translate ONLY the text inside <translate_only>...</translate_only>. NEVER translate, summarize, or continue from <reference_context>.",
        "- NEVER add explanations, notes, transliterations, bullet lists, or markdown formatting that are not present in the source.",
        _PERSIAN_ORTHOGRAPHY_RULES,
        "- Output ONLY the Persian translation itself. Zero preamble, zero notes, zero markdown fences.",
    ]

    if custom_prompt_note.strip():
        system_parts.append(f"Custom style/terminology instruction: {custom_prompt_note.strip()}")

    glossary_block = format_glossary_block(glossary or [], text)
    if glossary_block:
        system_parts.append(glossary_block)

    user_parts: list[str] = []
    ref_sections: list[str] = []
    is_short_book_heading = domain == "book" and len(text.strip()) < 35
    if not is_short_book_heading:
        if domain == "book":
            before_snippet = _trim_context_snippets(context_before, max_chars=260, from_end=True)
            if before_snippet:
                ref_sections.append(f"Preceding:\n{before_snippet}")
        else:
            before_snippet = _trim_context_snippets(context_before, max_chars=320, from_end=True)
            after_snippet = _trim_context_snippets(context_after, max_chars=200, from_end=False)
            if before_snippet:
                ref_sections.append(f"Preceding:\n{before_snippet}")
            if after_snippet:
                ref_sections.append(f"Following:\n{after_snippet}")

    if ref_sections:
        user_parts.append(
            "Reference context (for pronoun/tone continuity ONLY — DO NOT translate):\n"
            "<reference_context>\n" + "\n\n".join(ref_sections) + "\n</reference_context>"
        )
    user_parts.append(
        "Translate ONLY the English text inside <translate_only> to Persian:\n"
        f"<translate_only>\n{text}\n</translate_only>"
    )

    return [
        {"role": "system", "content": "\n".join(system_parts)},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def build_polish_messages(
    *,
    source_text: str,
    draft_translation: str,
    register: Register,
    domain: str,
    context_before: list[str] | None = None,
    glossary: list[GlossaryEntry] | None = None,
    genre_profile: GenreProfile = GenreProfile.GENERAL,
    custom_prompt_note: str = "",
) -> list[dict[str, str]]:
    """Build pass-2 editorial polish messages using source text + pass-1 draft."""
    system_parts = [
        "You are a senior Persian literary and subtitle editor.",
        "Refine the draft Persian translation against the original English so it reads like native Persian while staying 100% faithful to the source meaning.",
        _REGISTER_GUIDANCE.get(register, _REGISTER_GUIDANCE[Register.AUTO]),
        _GENRE_GUIDANCE.get(genre_profile, _GENRE_GUIDANCE[GenreProfile.GENERAL]),
        f"Domain: {domain}.",
        "Fix literal calques, awkward word order, and register mismatches.",
        _PERSIAN_ORTHOGRAPHY_RULES,
        "Output ONLY the final polished Persian translation. No explanations, no quotes, no commentary.",
    ]
    if custom_prompt_note.strip():
        system_parts.append(f"Custom style/terminology instruction: {custom_prompt_note.strip()}")
    glossary_block = format_glossary_block(glossary or [], source_text)
    if glossary_block:
        system_parts.append(glossary_block)

    user_parts: list[str] = []
    if not (domain == "book" and len(source_text.strip()) < 35):
        before_snippet = _trim_context_snippets(context_before, max_chars=260, from_end=True)
        if before_snippet:
            user_parts.append(f"<reference_context>\n{before_snippet}\n</reference_context>")
    user_parts.append(f"Original English:\n{source_text}")
    user_parts.append(f"Draft Persian:\n{draft_translation}")
    user_parts.append("Polished Persian translation:")

    return [
        {"role": "system", "content": "\n".join(system_parts)},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def build_qa_repair_messages(
    *,
    source_text: str,
    bad_translation: str,
    issues: list[str],
    register: Register,
    genre_profile: GenreProfile,
    glossary: list[GlossaryEntry] | None = None,
    custom_prompt_note: str = "",
) -> list[dict[str, str]]:
    """Build a targeted QA repair prompt to fix script leakage, glossary, or untranslated issues."""
    system_parts = [
        "You are a senior Persian quality-assurance editor.",
        "The candidate Persian translation below failed automated quality checks.",
        "Repair the translation so it fixes ALL listed issues while staying 100% faithful to the English source.",
        _REGISTER_GUIDANCE.get(register, _REGISTER_GUIDANCE[Register.AUTO]),
        _GENRE_GUIDANCE.get(genre_profile, _GENRE_GUIDANCE[GenreProfile.GENERAL]),
        _PERSIAN_ORTHOGRAPHY_RULES,
        "- Translate ONLY the Original English text below. Remove any leaked surrounding context, explanations, transliterations, bullet points, or foreign-script tokens.",
        "- Output ONLY the repaired Persian translation. No explanations, no quotes, no markdown fences.",
    ]
    if custom_prompt_note.strip():
        system_parts.append(f"Custom style/terminology instruction: {custom_prompt_note.strip()}")
    glossary_block = format_glossary_block(glossary or [], source_text)
    if glossary_block:
        system_parts.append(glossary_block)

    issues_text = "\n".join(f"- {issue}" for issue in issues)
    user_content = (
        f"Detected QA issues to fix:\n{issues_text}\n\n"
        f"Original English:\n{source_text}\n\n"
        f"Flawed Persian translation:\n{bad_translation}\n\n"
        "Repaired Persian translation:"
    )
    return [
        {"role": "system", "content": "\n".join(system_parts)},
        {"role": "user", "content": user_content},
    ]


def build_explain_messages(
    *,
    text: str,
    context_before: list[str] | None = None,
    glossary: list[GlossaryEntry] | None = None,
) -> list[dict[str, str]]:
    """Build prompt asking for structured JSON line breakdown."""
    system = (
        "You are a bilingual English-Persian linguist and subtitle/literary analyst. "
        "Analyze the given English line and respond ONLY with valid JSON matching this exact schema:\n"
        "{\n"
        '  "natural_translation": "Natural idiomatic Persian translation",\n'
        '  "literal_translation": "Close word-for-word Persian rendering",\n'
        '  "register_note": "Brief note in English/Persian on tone, register, and cultural nuance",\n'
        '  "idioms_and_slang": [\n'
        '    {"term": "idiom or phrase", "meaning": "meaning in English", "equivalent": "Persian equivalent"}\n'
        "  ]\n"
        "}\n"
        "Do not include markdown code fences or extra text outside the JSON object."
    )
    glossary_block = format_glossary_block(glossary or [], text)
    if glossary_block:
        system += "\n" + glossary_block

    parts = []
    if context_before:
        parts.append("Context:\n" + "\n".join(context_before))
    parts.append(f"Analyze this line:\n{text}")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def build_register_detection_messages(sample_texts: list[str], domain: str) -> list[dict[str, str]]:
    """Build prompt to classify sample text into one of the supported registers."""
    joined = "\n---\n".join(t for t in sample_texts if t.strip())
    system = (
        "Classify the dominant register of the English text samples for Persian translation. "
        "Choose exactly ONE label from: colloquial, literary, technical, formal. "
        'Respond ONLY with JSON: {"register": "<label>"}.'
    )
    user = f"Domain: {domain}\n\nSamples:\n{joined}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def build_glossary_extraction_messages(text: str, candidates_block: str = "") -> list[dict[str, str]]:
    """Build prompt for senior Persian editor glossary curation from text + mined candidates."""
    system = (
        "You are a senior Persian book editor and terminologist curating a locked translation glossary.\n"
        "Select ONLY high-value specialized/worldbuilding terms, coined words or neologisms, "
        "organizations, institutions, titles, slogans, and key recurring character or place names "
        "(up to 30 entries).\n"
        "FORBIDDEN: Do NOT include generic everyday English words (ordinary verbs, adjectives, "
        "adverbs, prepositions, common everyday nouns, or capitalized common words like IS, WAR, PART, CHAPTER).\n"
        "For each selected term, provide ONE canonical, idiomatic Persian equivalent (standard ی/ک) "
        "and a concise category note (e.g., character, place, organization, neologism, technical term).\n"
        "Respond ONLY with a valid JSON object matching this exact schema:\n"
        '{"entries": [{"source_term": "...", "target_term": "...", "note": "..."}]}\n'
        "Example output:\n"
        '{"entries": [{"source_term": "telescreen", "target_term": "تله‌اسکرین", "note": "neologism"}, '
        '{"source_term": "Ministry of Truth", "target_term": "وزارت حقیقت", "note": "organization"}]}'
    )
    user_parts: list[str] = []
    if candidates_block.strip():
        user_parts.append(candidates_block.strip())
    excerpt_limit = 1500 if candidates_block.strip() else 3500
    if text.strip():
        user_parts.append(f"Representative source excerpt:\n{text.strip()[:excerpt_limit]}")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]
