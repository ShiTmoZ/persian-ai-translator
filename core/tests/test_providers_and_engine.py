"""Tests for async providers and TranslationEngine orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from translator_core.engine import TranslationEngine
from translator_core.models import (
    GlossaryEntry,
    ProviderType,
    Register,
    TranslationConfig,
    TranslationRequest,
)
from translator_core.providers import (
    GeminiProvider,
    OllamaProvider,
    OpenAICompatProvider,
)


@pytest.mark.asyncio
async def test_http_providers_with_mock_transport() -> None:
    def ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:14b"}, {"name": "gemma3:12b"}]})
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            assert body["model"] == "qwen2.5:14b"
            return httpx.Response(200, json={"message": {"content": "سلام"}})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(ollama_handler)) as client:
        ollama = OllamaProvider("http://127.0.0.1:11434", client=client)
        assert await ollama.list_models() == ["qwen2.5:14b", "gemma3:12b"]
        assert await ollama.generate(model="qwen2.5:14b", messages=[{"role": "user", "content": "hi"}]) == "سلام"

    def openai_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer sk-test"
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ترجمه آزمایشی"}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(openai_handler)) as client:
        oa = OpenAICompatProvider("https://api.example.com/v1", api_key="sk-test", client=client)
        out = await oa.generate(model="gpt-4o-mini", messages=[{"role": "user", "content": "test"}])
        assert out == "ترجمه آزمایشی"

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        assert "key=gem-key" in str(request.url)
        body = json.loads(request.content.decode("utf-8"))
        assert "systemInstruction" in body
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "خروجی جمنای"}]}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(gemini_handler)) as client:
        gem = GeminiProvider(api_key="gem-key", client=client)
        out = await gem.generate(
            model="gemini-2.5-pro",
            messages=[
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hello"},
            ],
        )
        assert out == "خروجی جمنای"


@pytest.mark.asyncio
async def test_engine_fallback_cache_twopass_and_refusal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, list[dict[str, str]]]] = []

    class FakeProvider:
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
            if "swear" in user_msg and "abliterate" not in model:
                return "I'm sorry, I cannot translate profanity or offensive content."
            if "swear" in user_msg and "abliterate" in model:
                return "لعنتی، برو کنار!"
            if "Draft Persian:" in user_msg:
                return "ترجمه صیقل‌خورده"
            if "man => رفیق" in messages[0]["content"] and "Hey man" in user_msg:
                return "سلام رفیق!"
            if json_mode and "natural_translation" in messages[0]["content"]:
                return json.dumps(
                    {
                        "natural_translation": "بی‌خیال شو رفیق",
                        "literal_translation": "عرقش را نریز",
                        "register_note": "Colloquial slang",
                        "idioms_and_slang": [
                            {"term": "don't sweat it", "meaning": "don't worry", "equivalent": "بی‌خیال"}
                        ],
                    }
                )
            if json_mode and "register" in messages[0]["content"]:
                return '{"register": "colloquial"}'
            if json_mode and "entries" in messages[0]["content"]:
                return '{"entries": [{"source_term": "Gondor", "target_term": "گاندور", "note": "kingdom"}]}'
            return "پیش‌نویس اول"

        async def health_check(self) -> dict[str, Any]:
            return {"ok": True, "provider": "ollama", "models": ["qwen2.5:14b"]}

        async def aclose(self) -> None:
            return None

    cfg = TranslationConfig(
        primary_model="qwen3.5:9b",  # not installed -> should fall back to qwen2.5:14b
        draft_model="translategemma:12b",  # not installed -> should fall back
        uncensored_model="huihui_ai/qwen2.5-abliterate:14b",
        db_path=str(tmp_path / "engine.db"),
    )
    engine = TranslationEngine(cfg)

    async def fake_list_models() -> list[str]:
        return ["gemma3:12b", "qwen2.5:14b", "huihui_ai/qwen2.5-abliterate:14b"]

    monkeypatch.setattr(engine, "list_ollama_models", fake_list_models)
    monkeypatch.setattr(engine, "_build_provider", lambda: FakeProvider())

    try:
        # 1. Dynamic model resolution fallback
        resolved = await engine.resolve_available_model("qwen3.5:9b")
        assert resolved == "gemma3:12b"

        # 2. Single-pass + cache hit
        req = TranslationRequest(text="Hey man, how's it going?", domain="subtitle")
        res1 = await engine.translate(req)
        assert res1.model_used == "gemma3:12b"
        assert res1.detected_register == Register.COLLOQUIAL
        assert res1.from_cache is False
        assert len(calls) == 1

        res2 = await engine.translate(req)
        assert res2.from_cache is True
        assert len(calls) == 1  # served from cache

        # 3. Glossary change invalidates cache
        engine.upsert_glossary_entry(GlossaryEntry(source_term="man", target_term="رفیق"))
        res3 = await engine.translate(req)
        assert res3.from_cache is False
        assert len(calls) == 2

        # 4. Two-pass translation
        res_2p = await engine.translate(
            TranslationRequest(text="The stars shone over the valley.", domain="book", two_pass=True)
        )
        assert res_2p.two_pass_used is True
        assert res_2p.draft_text == "پیش‌نویس اول"
        assert res_2p.translated_text == "ترجمه صیقل‌خورده"

        # 5. Refusal -> uncensored fallback
        res_ref = await engine.translate(
            TranslationRequest(text="What the swear word, move!", domain="subtitle")
        )
        assert res_ref.used_uncensored_fallback is True
        assert res_ref.model_used == "huihui_ai/qwen2.5-abliterate:14b"
        assert res_ref.translated_text == "لعنتی، برو کنار!"

        # 6. Subtitle batch context sliding
        sub_out = await engine.translate_subtitle_batch(
            [(1, "Line one."), (2, "Line two.")],
            project_id="movie_x",
            context_before=["Line zero."],
        )
        assert set(sub_out.keys()) == {1, 2}

        # 7. Explain, register detection, glossary extraction
        expl = await engine.explain_line("Don't sweat it!")
        assert expl.natural_translation == "بی‌خیال شو رفیق"
        assert len(expl.idioms_and_slang) == 1

        reg = await engine.detect_register(["Yo, what's up?"])
        assert reg == Register.COLLOQUIAL

        suggestions = await engine.extract_glossary_suggestions("King of Gondor", "lotr")
        assert len(suggestions) == 1
        assert suggestions[0].target_term == "گاندور"
        assert suggestions[0].project_id == "lotr"
    finally:
        await engine.aclose()


@pytest.mark.asyncio
async def test_ollama_num_ctx_ps_and_two_pass_chunk_no_thrash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "gemma3:12b",
                            "size": 8_000_000_000,
                            "size_vram": 5_600_000_000,
                        }
                    ]
                },
            )
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            assert body["options"]["num_ctx"] == 2048
            assert body["keep_alive"] == "10m"
            return httpx.Response(200, json={"message": {"content": "سلام"}})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(ollama_handler)) as client:
        ollama = OllamaProvider("http://127.0.0.1:11434", client=client)
        ps = await ollama.list_running_models()
        assert len(ps) == 1
        assert ps[0]["name"] == "gemma3:12b"
        assert ps[0]["gpu_percent"] == 70
        out = await ollama.generate(
            model="gemma3:12b",
            messages=[{"role": "user", "content": "hi"}],
            num_ctx=2048,
            keep_alive="10m",
        )
        assert out == "سلام"

    call_order: list[str] = []

    class FakeTwoPassProvider:
        async def generate(
            self,
            *,
            model: str,
            messages: list[dict[str, str]],
            temperature: float = 0.25,
            json_mode: bool = False,
        ) -> str:
            call_order.append(model)
            if "Draft Persian:" in messages[-1]["content"]:
                return "صیقل‌خورده"
            return "پیش‌نویس"

        async def health_check(self) -> dict[str, Any]:
            return {"ok": True}

        async def aclose(self) -> None:
            return None

    cfg = TranslationConfig(
        primary_model="aya-expanse:8b",
        draft_model="gemma3:12b",
        two_pass=True,
        ollama_num_ctx=4096,
        db_path=str(tmp_path / "twopass.db"),
    )
    engine = TranslationEngine(cfg)

    async def fake_list_models(force_refresh: bool = False) -> list[str]:
        return ["aya-expanse:8b", "gemma3:12b"]

    monkeypatch.setattr(engine, "list_ollama_models", fake_list_models)
    monkeypatch.setattr(engine, "_build_provider", lambda: FakeTwoPassProvider())

    try:
        reqs = [
            TranslationRequest(text="First paragraph.", domain="book"),
            TranslationRequest(text="Second paragraph.", domain="book"),
            TranslationRequest(text="Third paragraph.", domain="book"),
        ]
        results = await engine.translate_batch(reqs)
        assert len(results) == 3
        assert all(r.translated_text == "صیقل‌خورده" for r in results)
        # All drafts must run consecutively before all polishes (no per-paragraph thrashing)
        assert call_order == [
            "gemma3:12b",
            "gemma3:12b",
            "gemma3:12b",
            "aya-expanse:8b",
            "aya-expanse:8b",
            "aya-expanse:8b",
        ]
    finally:
        await engine.aclose()
