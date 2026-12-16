"""Unit tests for QA checks, whole-book term miner, new MT providers, genre prompts, and engine upgrades."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from translator_core import GenreProfile
from translator_core.config_store import load_config
from translator_core.engine import TranslationEngine
from translator_core.models import (
    GlossaryEntry,
    ProviderType,
    Register,
    TranslationConfig,
    TranslationRequest,
    TranslationResult,
)
from translator_core.prompts import (
    build_glossary_extraction_messages,
    build_polish_messages,
    build_qa_repair_messages,
    build_translation_messages,
    clean_translation_output,
)
from translator_core.providers import (
    DeepLProvider,
    GoogleTranslateProvider,
    LibreTranslateProvider,
    OpenAICompatProvider,
    ProviderError,
)
from translator_core.qa import (
    check_translation_quality,
    format_mined_candidates_for_prompt,
    mine_book_term_candidates,
)
from translator_core.storage import TranslationStorage, build_cache_key


def test_qa_detects_script_leakage_allows_source_math_and_checks_glossary() -> None:
    # 1. Greek leakage in Persian prose not present in source -> flagged
    warnings = check_translation_quality(
        source_text="The patrols kept watch over the street.",
        translated_text="گشت‌ها خیابان را περιπολούν می‌کردند.",
        glossary=[],
    )
    assert any("Greek" in w and "περιπολούν" in w for w in warnings)

    # 2. Greek math symbols present in source -> allowed
    math_warnings = check_translation_quality(
        source_text="Compute the sum Σ and learning rate α for the model.",
        translated_text="مجموع Σ و نرخ یادگیری α را برای مدل محاسبه کنید.",
        glossary=[],
    )
    assert math_warnings == []

    # 3. Cyrillic/CJK leakage -> flagged
    cjk_warnings = check_translation_quality(
        source_text="He opened the heavy iron door.",
        translated_text="او در آهنی سنگین را 打開 کرد.",
        glossary=[],
    )
    assert any("CJK" in w for w in cjk_warnings)

    # 4. Locked glossary mismatch & ZWNJ / Arabic Yeh-Kaf tolerance
    glossary = [GlossaryEntry(source_term="Ministry of Truth", target_term="وزارت حقیقت")]
    miss = check_translation_quality(
        source_text="He worked at the Ministry of Truth every day.",
        translated_text="او هر روز در وزارت راستی کار می‌کرد.",
        glossary=glossary,
    )
    assert miss == ["Glossary mismatch: 'Ministry of Truth' must be rendered as 'وزارت حقیقت'"]

    # ZWNJ and Arabic ك/ي in translated text still match
    ok_zwnj = check_translation_quality(
        source_text="He worked at the Ministry of Truth every day.",
        translated_text="او هر روز در وزارت\u200cحقيقت کار مي\u200cكرد.",
        glossary=glossary,
    )
    assert ok_zwnj == []

    # 5. Severe untranslated output (>= 40 chars source, Latin-dominant output)
    untrans = check_translation_quality(
        source_text="It was a bright cold day in April, and the clocks were striking thirteen.",
        translated_text="It was a bright cold day in April, and the clocks were striking thirteen.",
        glossary=[],
    )
    assert "Output appears largely untranslated" in untrans


def test_whole_book_term_miner_1984_style() -> None:
    blocks = [
        "Winston walked down Victory Mansions past the telescreen. The telescreen could not be turned off.",
        "In Oceania, Big Brother watches through every telescreen. The Ministry of Truth stood tall.",
        "At the Ministry of Truth, Winston rewrote old records in Newspeak for the Inner Party.",
        "The Thought Police hunted anyone guilty of thoughtcrime or doublethink, said Winston.",
        "Doublethink meant holding two contradictory beliefs, a core rule of Ingsoc in Oceania.",
        "Every day the Thought Police arrested people for doublethink and thoughtcrime; Newspeak grew smaller.",
        "Later, Winston noticed how Newspeak erased old meanings and reinforced doublethink.",
        "Someone remembered something different through the window, and thought about ordinary people.",
        "He remembered something different through that long afternoon, though he thought carefully.",
        "Another person remembered something different through the fog and thought about dinner.",
    ]
    candidates = mine_book_term_candidates(blocks, max_candidates=40)
    terms = {c["term"] for c in candidates}
    terms_lower = {t.lower() for t in terms}

    assert "Ministry of Truth" in terms
    assert "Thought Police" in terms
    assert "Winston" in terms
    assert "telescreen" in terms_lower
    assert "doublethink" in terms_lower
    assert "newspeak" in terms_lower

    # Generic everyday words must be filtered out even when repeated 3+ times or in ALL CAPS
    for common in ("remembered", "something", "different", "through", "thought"):
        assert common not in terms_lower
    assert "is" not in terms_lower
    assert "war" not in terms_lower

    formatted = format_mined_candidates_for_prompt(candidates)
    assert "Ministry of Truth" in formatted
    assert "telescreen" in formatted.lower()


def test_genre_profiles_orthography_and_glossary_prompt() -> None:
    for profile in GenreProfile:
        msgs = build_translation_messages(
            text="The equation uses α and β.",
            model_name="qwen2.5:14b",
            register=Register.AUTO,
            domain="book",
            genre_profile=profile,
            custom_prompt_note="Keep footnotes concise.",
        )
        assert len(msgs) == 2
        assert "Keep footnotes concise." in msgs[0]["content"]
        assert "Greek" in msgs[0]["content"]

    tg_msgs = build_translation_messages(
        text="Welcome to Oceania.",
        model_name="translategemma:12b",
        register=Register.LITERARY,
        domain="book",
        glossary=[GlossaryEntry(source_term="Oceania", target_term="اوشینیا")],
        genre_profile=GenreProfile.LITERARY_NOVEL,
    )
    assert len(tg_msgs) == 1
    assert "English (en)" in tg_msgs[0]["content"]
    assert "Persian (fa)" in tg_msgs[0]["content"]
    assert "Oceania => اوشینیا" in tg_msgs[0]["content"]
    assert "literary_novel" in tg_msgs[0]["content"]

    polish_msgs = build_polish_messages(
        source_text="He entered the Ministry.",
        draft_translation="او وارد وزارت شد.",
        register=Register.LITERARY,
        domain="book",
        genre_profile=GenreProfile.LITERARY_NOVEL,
        custom_prompt_note="Use smooth literary rhythm.",
    )
    assert "Literary Novel" in polish_msgs[0]["content"]
    assert "Use smooth literary rhythm." in polish_msgs[0]["content"]

    repair_msgs = build_qa_repair_messages(
        source_text="The Thought Police watched.",
        bad_translation="پلیس περιπολούν می‌کرد.",
        issues=["Foreign script leakage (Greek): περιπολούν"],
        register=Register.LITERARY,
        genre_profile=GenreProfile.LITERARY_NOVEL,
        glossary=[GlossaryEntry(source_term="Thought Police", target_term="پلیس اندیشه")],
    )
    assert "περιπολούν" in repair_msgs[1]["content"]
    assert "Thought Police => پلیس اندیشه" in repair_msgs[0]["content"]

    gloss_msgs = build_glossary_extraction_messages(
        "Winston lived in Oceania.",
        candidates_block="- Oceania [proper_noun, x5]",
    )
    assert '"entries"' in gloss_msgs[0]["content"]
    assert "Oceania [proper_noun, x5]" in gloss_msgs[1]["content"]


def test_backward_compat_config_and_cache_key_with_genre(tmp_path: Path) -> None:
    legacy_cfg_path = tmp_path / "legacy_config.json"
    legacy_cfg_path.write_text(
        json.dumps({"provider": "ollama", "primary_model": "gemma3:12b"}),
        encoding="utf-8",
    )
    cfg = load_config(legacy_cfg_path)
    assert cfg.genre_profile == GenreProfile.GENERAL
    assert cfg.enable_post_qa is True
    assert cfg.gemini_model == "gemini-3.5-flash-lite"
    assert cfg.analysis_model == ""

    k1 = build_cache_key(
        source_text="Hello",
        project_id="p1",
        domain="book",
        register=Register.LITERARY,
        model_name="qwen2.5:14b",
        provider=ProviderType.OLLAMA,
        two_pass=False,
        context_before=[],
        context_after=[],
        glossary_hash="empty",
        genre_profile="literary_novel",
    )
    k2 = build_cache_key(
        source_text="Hello",
        project_id="p1",
        domain="book",
        register=Register.LITERARY,
        model_name="qwen2.5:14b",
        provider=ProviderType.OLLAMA,
        two_pass=False,
        context_before=[],
        context_after=[],
        glossary_hash="empty",
        genre_profile="academic_paper",
    )
    assert k1 != k2

    storage = TranslationStorage(tmp_path / "qa_cache.db")
    try:
        res = TranslationResult(
            source_text="Hello",
            translated_text="سلام",
            detected_register=Register.FORMAL,
            model_used="qwen2.5:14b",
            provider_used=ProviderType.OLLAMA,
            qa_warnings=["sample warning"],
            qa_repaired=True,
        )
        storage.put_cached_translation(k1, "p1", "book", res)
        cached = storage.get_cached_translation(k1)
        assert cached is not None
        assert cached.qa_warnings == ["sample warning"]
        assert cached.qa_repaired is True
    finally:
        storage.close()


@pytest.mark.asyncio
async def test_new_mt_providers_and_openrouter_header() -> None:
    # 1. GoogleTranslateProvider (chunking >4000 chars + GTX parsing)
    gtx_calls: list[str] = []

    def gtx_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/translate_a/single"
        assert request.url.params["client"] == "gtx"
        assert request.url.params["sl"] == "en"
        assert request.url.params["tl"] == "fa"
        assert request.url.params["dt"] == "t"
        q = request.url.params["q"]
        gtx_calls.append(q)
        return httpx.Response(200, json=[[["سلام ", q, None, None], ["دنيا", "", None, None]]])

    async with httpx.AsyncClient(transport=httpx.MockTransport(gtx_handler)) as client:
        gt = GoogleTranslateProvider(client=client)
        long_text = ("This is a test sentence. " * 220).strip()
        assert len(long_text) > 4000
        out = await gt.generate(model="google_translate", messages=[{"role": "user", "content": long_text}])
        assert len(gtx_calls) >= 2
        assert all(len(c) <= 4000 for c in gtx_calls)
        assert "سلام دنیا" in out  # Arabic Yeh normalized to Persian ی
        hc = await gt.health_check()
        assert hc["ok"] is True

    # 2. LibreTranslateProvider
    def lt_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/languages":
            return httpx.Response(200, json=[{"code": "en", "name": "English"}, {"code": "fa", "name": "Persian"}])
        if request.url.path == "/translate":
            body = json.loads(request.content.decode("utf-8"))
            assert body["source"] == "en"
            assert body["target"] == "fa"
            assert body["api_key"] == "lt-key"
            return httpx.Response(200, json={"translatedText": "سلام جهان"})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(lt_handler)) as client:
        lt = LibreTranslateProvider("https://lt.example.com", api_key="lt-key", client=client)
        assert await lt.generate(model="libretranslate", messages=[{"role": "user", "content": "Hello world"}]) == "سلام جهان"
        hc = await lt.health_check()
        assert hc["ok"] is True
        assert hc["supports_fa"] is True

    # 3. DeepLProvider
    def deepl_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "DeepL-Auth-Key dl-key"
        if request.url.path == "/v2/usage":
            return httpx.Response(200, json={"character_count": 10, "character_limit": 500000})
        if request.url.path == "/v2/translate":
            body = json.loads(request.content.decode("utf-8"))
            assert body["target_lang"] == "FA"
            if "reject_me" in body["text"][0]:
                return httpx.Response(400, json={"message": "Value for 'target_lang' not supported."})
            return httpx.Response(200, json={"translations": [{"text": "ترجمه دیپ‌ال"}]})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(deepl_handler)) as client:
        dl = DeepLProvider(api_key="dl-key", base_url="https://api-free.deepl.com", client=client)
        assert await dl.generate(model="deepl", messages=[{"role": "user", "content": "Hello"}]) == "ترجمه دیپ‌ال"
        assert (await dl.health_check())["ok"] is True
        with pytest.raises(ProviderError, match="FA"):
            await dl.generate(model="deepl", messages=[{"role": "user", "content": "reject_me"}])

    dl_no_key = DeepLProvider(api_key="")
    with pytest.raises(ProviderError, match="API key"):
        await dl_no_key.generate(model="deepl", messages=[{"role": "user", "content": "hi"}])
    await dl_no_key.aclose()

    # 4. OpenRouter X-Title header
    def openrouter_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-Title"] == "EN-FA Translator"
        return httpx.Response(200, json={"choices": [{"message": {"content": "سلام"}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(openrouter_handler)) as client:
        oa = OpenAICompatProvider("https://openrouter.ai/api/v1", api_key="or-key", client=client)
        assert await oa.generate(model="openrouter/free", messages=[{"role": "user", "content": "hi"}]) == "سلام"


@pytest.mark.asyncio
async def test_resolve_analysis_model_and_post_qa_autorepair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, list[dict[str, str]]]] = []

    class RepairFakeProvider:
        async def generate(
            self,
            *,
            model: str,
            messages: list[dict[str, str]],
            temperature: float = 0.25,
            json_mode: bool = False,
        ) -> str:
            calls.append((model, messages))
            user_msg = messages[-1]["content"]
            if "Detected QA issues to fix:" in user_msg:
                return "گشت‌های پلیس اندیشه در خیابان گشت می‌زدند."
            if json_mode and "entries" in messages[0]["content"]:
                return '{"entries": [{"source_term": "Newspeak", "target_term": "گفتارنو", "note": "neologism"}]}'
            return "گشت‌های پلیس در خیابان περιπολούν می‌کردند."

        async def health_check(self) -> dict[str, Any]:
            return {"ok": True}

        async def aclose(self) -> None:
            return None

    cfg = TranslationConfig(
        provider=ProviderType.OLLAMA,
        primary_model="translategemma:12b",
        enable_post_qa=True,
        genre_profile=GenreProfile.LITERARY_NOVEL,
        db_path=str(tmp_path / "qa_engine.db"),
    )
    engine = TranslationEngine(cfg)

    async def fake_list_models(force_refresh: bool = False) -> list[str]:
        return ["translategemma:12b", "gemma3:12b", "qwen2.5:14b"]

    monkeypatch.setattr(engine, "list_ollama_models", fake_list_models)
    monkeypatch.setattr(engine, "_build_provider", lambda: RepairFakeProvider())

    try:
        # 1. resolve_analysis_model skips translategemma:12b and picks qwen2.5:14b
        assert await engine.resolve_analysis_model() == "qwen2.5:14b"

        # 2. Respects configured analysis_model when not translategemma
        engine.config.analysis_model = "gemma3:12b"
        assert await engine.resolve_analysis_model() == "gemma3:12b"

        # 3. Ignores configured analysis_model if someone puts translategemma in it
        engine.config.analysis_model = "translategemma:4b"
        assert await engine.resolve_analysis_model() == "qwen2.5:14b"
        engine.config.analysis_model = ""

        # 4. Post-QA auto-repair fixes Greek leak + glossary mismatch using analysis model
        engine.upsert_glossary_entry(
            GlossaryEntry(source_term="Thought Police", target_term="پلیس اندیشه", project_id="1984")
        )
        res = await engine.translate(
            TranslationRequest(
                text="The Thought Police patrolled the street.",
                project_id="1984",
                domain="book",
            )
        )
        assert res.qa_repaired is True
        assert res.qa_warnings == []
        assert "περιπολούν" not in res.translated_text
        assert "پلیس اندیشه" in res.translated_text
        assert calls[0][0] == "translategemma:12b"
        assert calls[1][0] == "qwen2.5:14b"  # repair ran on analysis chat model

        # 5. Glossary extraction uses analysis model + blocks_text
        entries = await engine.extract_glossary_suggestions(
            "",
            project_id="1984",
            blocks_text=[
                "Newspeak was the official language of Oceania.",
                "Newspeak replaced Oldspeak across Oceania.",
                "In Oceania, Newspeak reduced vocabulary.",
            ],
        )
        assert len(entries) == 1
        assert entries[0].source_term == "Newspeak"
        assert calls[-1][0] == "qwen2.5:14b"
        assert "Newspeak" in calls[-1][1][-1]["content"]
    finally:
        await engine.aclose()


@pytest.mark.asyncio
async def test_engine_mt_provider_and_glossary_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mt_calls: list[str] = []

    class FakeMTProvider:
        async def generate(
            self,
            *,
            model: str,
            messages: list[dict[str, str]],
            temperature: float = 0.25,
            json_mode: bool = False,
        ) -> str:
            text = messages[-1]["content"]
            mt_calls.append(text)
            if text == "Winston":
                return "وینستون"
            if text == "Ministry of Truth":
                return "وزارت حقیقت"
            return "او در وزارت راستی کار می‌کرد."

        async def health_check(self) -> dict[str, Any]:
            return {"ok": True}

        async def aclose(self) -> None:
            return None

    cfg = TranslationConfig(
        provider=ProviderType.GOOGLE_TRANSLATE,
        two_pass=True,
        enable_post_qa=True,
        db_path=str(tmp_path / "mt_engine.db"),
    )
    engine = TranslationEngine(cfg)

    async def no_ollama(force_refresh: bool = False) -> list[str]:
        return []

    monkeypatch.setattr(engine, "list_ollama_models", no_ollama)
    monkeypatch.setattr(engine, "_build_provider", lambda: FakeMTProvider())

    try:
        engine.upsert_glossary_entry(
            GlossaryEntry(source_term="Ministry of Truth", target_term="وزارت حقیقت", project_id="mt")
        )
        res = await engine.translate(
            TranslationRequest(text="He worked at the Ministry of Truth.", project_id="mt", domain="book")
        )
        assert res.two_pass_used is False  # bypassed for MT
        assert res.qa_repaired is False
        assert len(res.qa_warnings) == 1
        assert "Ministry of Truth" in res.qa_warnings[0]
        assert mt_calls == ["He worked at the Ministry of Truth."]

        # Without Ollama chat models, MT provider translates top mined candidates
        suggestions = await engine.extract_glossary_suggestions(
            "",
            project_id="mt",
            blocks_text=[
                "In the Ministry of Truth, Winston worked.",
                "Ministry of Truth records changed, thought Winston.",
                "At lunch Winston met friends.",
            ],
        )
        terms = {s.source_term: s.target_term for s in suggestions}
        assert terms["Ministry of Truth"] == "وزارت حقیقت"
        assert terms["Winston"] == "وینستون"
    finally:
        await engine.aclose()


@pytest.mark.asyncio
async def test_two_pass_chunk_post_qa_autorepair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    class TwoPassQAFakeProvider:
        async def generate(
            self,
            *,
            model: str,
            messages: list[dict[str, str]],
            temperature: float = 0.25,
            json_mode: bool = False,
        ) -> str:
            calls.append(model)
            user_msg = messages[-1]["content"]
            if "Detected QA issues to fix:" in user_msg:
                return "او به تله‌اسکرین خیره شد."
            if "Draft Persian:" in user_msg:
                return "او به صفحه περιπολούν خیره شد."
            return "پیش‌نویس اول"

        async def health_check(self) -> dict[str, Any]:
            return {"ok": True}

        async def aclose(self) -> None:
            return None

    cfg = TranslationConfig(
        provider=ProviderType.OLLAMA,
        primary_model="gemma3:12b",
        draft_model="translategemma:12b",
        two_pass=True,
        enable_post_qa=True,
        db_path=str(tmp_path / "twopass_qa.db"),
    )
    engine = TranslationEngine(cfg)

    async def fake_list_models(force_refresh: bool = False) -> list[str]:
        return ["translategemma:12b", "gemma3:12b"]

    monkeypatch.setattr(engine, "list_ollama_models", fake_list_models)
    monkeypatch.setattr(engine, "_build_provider", lambda: TwoPassQAFakeProvider())

    try:
        out = await engine.translate_two_pass_chunk(
            [TranslationRequest(text="He stared at the telescreen.", domain="book")]
        )
        assert len(out) == 1
        assert out[0].qa_repaired is True
        assert out[0].qa_warnings == []
        assert out[0].translated_text == "او به تله‌اسکرین خیره شد."
        assert calls == ["translategemma:12b", "gemma3:12b", "gemma3:12b"]
    finally:
        await engine.aclose()


def test_context_gating_translate_only_tags_and_runaway_commentary_qa() -> None:
    long_paras = [
        "It was a bright cold day in April, and the clocks were striking thirteen across the whole city of London.",
        "Winston Smith slipped quickly through the glass doors of Victory Mansions to escape the gritty wind.",
    ]
    # Short book heading (< 35 chars) must omit context completely
    heading_msgs = build_translation_messages(
        text="Chapter 1",
        model_name="aya-expanse:8b",
        register=Register.LITERARY,
        domain="book",
        context_before=long_paras,
        context_after=long_paras,
    )
    assert "<reference_context>" not in heading_msgs[1]["content"]
    assert "<translate_only>\nChapter 1\n</translate_only>" in heading_msgs[1]["content"]
    assert "clocks were striking" not in heading_msgs[1]["content"]

    # Normal book paragraph caps context_before and drops context_after
    para_msgs = build_translation_messages(
        text="He turned the brass key slowly in the lock and stepped into the dim hallway.",
        model_name="gemma3:12b",
        register=Register.LITERARY,
        domain="book",
        context_before=long_paras,
        context_after=["THIS AFTER PARAGRAPH MUST NOT APPEAR"],
    )
    assert "<reference_context>" in para_msgs[1]["content"]
    assert "THIS AFTER PARAGRAPH MUST NOT APPEAR" not in para_msgs[1]["content"]
    assert "<translate_only>" in para_msgs[1]["content"]

    assert clean_translation_output("<translate_only>فصل ۱</translate_only>") == "فصل ۱"

    # Runaway length QA check (e.g. Chapter 1 translating whole following chapter)
    runaway_warnings = check_translation_quality(
        source_text="Chapter 1",
        translated_text="فصل اول: " + ("روز سرد و روشنی در ماه آوریل بود و ساعت‌ها سیزده ضربه می‌زدند. " * 6),
        glossary=[],
    )
    assert any("disproportionately long" in w for w in runaway_warnings)

    # Unsolicited markdown commentary check
    commentary_warnings = check_translation_quality(
        source_text="WAR IS PEACE",
        translated_text="جنگ صلح است\n\n**توضیح:** این جمله یک شعار متناقض است.",
        glossary=[],
    )
    assert any("unsolicited translator commentary" in w for w in commentary_warnings)

    # Normal clean translation passes with zero warnings
    clean_warnings = check_translation_quality(
        source_text="Chapter 1",
        translated_text="فصل ۱",
        glossary=[],
    )
    assert clean_warnings == []


@pytest.mark.asyncio
async def test_glossary_prompt_compact_and_retry_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    many_candidates = [
        {
            "term": f"SpecialTerm{i}",
            "kind": "neologism" if i % 2 == 0 else "proper_noun",
            "count": 50 - i,
            "sample_context": "A very long representative sentence " * 5,
        }
        for i in range(60)
    ]
    cand_block = format_mined_candidates_for_prompt(many_candidates)
    msgs = build_glossary_extraction_messages("Long excerpt " * 600, candidates_block=cand_block)
    total_chars = len(msgs[0]["content"]) + len(msgs[1]["content"])
    assert total_chars < 5000
    assert "[" not in cand_block

    calls = {"n": 0}

    class GlossaryRetryFakeProvider:
        async def generate(
            self,
            *,
            model: str,
            messages: list[dict[str, str]],
            temperature: float = 0.25,
            json_mode: bool = False,
        ) -> str:
            calls["n"] += 1
            if calls["n"] == 1:
                return '{"Winston": ["proper_noun", "x5"]}'
            return '{"entries": [{"source_term": "telescreen", "target_term": "تله‌اسکرین", "note": "neologism"}]}'

        async def health_check(self) -> dict[str, Any]:
            return {"ok": True}

        async def aclose(self) -> None:
            return None

    cfg = TranslationConfig(
        provider=ProviderType.OLLAMA,
        primary_model="translategemma:12b",
        analysis_model="gemma3:12b",
        db_path=str(tmp_path / "glossary_retry.db"),
    )
    engine = TranslationEngine(cfg)

    async def fake_list_models(force_refresh: bool = False) -> list[str]:
        return ["translategemma:12b", "gemma3:12b"]

    monkeypatch.setattr(engine, "list_ollama_models", fake_list_models)
    monkeypatch.setattr(engine, "_build_provider", lambda: GlossaryRetryFakeProvider())

    try:
        entries = await engine.extract_glossary_suggestions(
            "Sample text.",
            project_id="book_x",
            blocks_text=[
                "Winston watched the telescreen in Oceania.",
                "The telescreen and Ministry of Truth watched Winston.",
                "Winston saw the telescreen again.",
            ],
        )
        assert calls["n"] == 2
        assert len(entries) == 1
        assert entries[0].source_term == "telescreen"
        assert entries[0].target_term == "تله‌اسکرین"
    finally:
        await engine.aclose()


@pytest.mark.asyncio
async def test_gemini_provider_filters_thought_parts_and_retries_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from translator_core.providers import GeminiProvider

    attempts = {"count": 0}

    async def fake_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr("translator_core.providers.asyncio.sleep", fake_sleep)

    def handler(_request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(503, json={"error": {"message": "high demand"}})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"thought": True, "text": "internal reasoning..."},
                                {"text": "سلام دنیا"},
                            ]
                        }
                    }
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = GeminiProvider(api_key="test-key", client=client)
    try:
        out = await provider.generate(
            model="gemini-3.5-flash-lite",
            messages=[{"role": "user", "content": "Hello world"}],
        )
        assert attempts["count"] == 2
        assert out == "سلام دنیا"
    finally:
        await provider.aclose()
        await client.aclose()




