"""Main TranslationEngine orchestrating prompts, providers, fallback, QA, and storage."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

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
from translator_core.prompts import (
    build_explain_messages,
    build_glossary_extraction_messages,
    build_polish_messages,
    build_qa_repair_messages,
    build_register_detection_messages,
    build_translation_messages,
    clean_translation_output,
    is_translategemma_model,
)
from translator_core.providers import (
    BaseLLMProvider,
    DeepLProvider,
    GeminiProvider,
    GoogleTranslateProvider,
    LibreTranslateProvider,
    OllamaProvider,
    OpenAICompatProvider,
)
from translator_core.qa import (
    check_translation_quality,
    format_mined_candidates_for_prompt,
    mine_book_term_candidates,
)
from translator_core.refusal import is_refusal
from translator_core.storage import TranslationStorage, build_cache_key

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
_COLLOQUIAL_MARKERS_RE = re.compile(
    r"\b(gonna|wanna|gotta|ain't|yeah|nah|dude|man|bro|kinda|sorta|don't|can't|won't|i'm|you're|it's|what's)\b",
    re.IGNORECASE,
)
_TECHNICAL_MARKERS_RE = re.compile(
    r"(`[^`]+`|\b(?:api|http|json|sql|cpu|gpu|async|await|docker|kubernetes|algorithm|function|parameter|latency|throughput)\b)",
    re.IGNORECASE,
)

_DEFAULT_OLLAMA_FALLBACKS = [
    "qwen3.5:9b",
    "gemma3:12b",
    "aya-expanse:8b",
    "qwen2.5:14b",
    "qwen2.5:7b-instruct-q4_K_M",
]

_ANALYSIS_CHAT_MODELS = [
    "qwen3.5:9b",
    "qwen2.5:14b",
    "gemma3:12b",
    "aya-expanse:8b",
    "qwen2.5:7b-instruct-q4_K_M",
    "huihui_ai/qwen2.5-abliterate:14b",
]

_MT_PROVIDERS = {
    ProviderType.GOOGLE_TRANSLATE,
    ProviderType.LIBRETRANSLATE,
    ProviderType.DEEPL,
}


def _extract_json_dict(raw: str) -> dict[str, Any]:
    cleaned = clean_translation_output(raw)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = _JSON_OBJECT_RE.search(cleaned)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def _heuristic_register(text: str, domain: str) -> Register:
    if _TECHNICAL_MARKERS_RE.search(text):
        return Register.TECHNICAL
    if domain == "subtitle" or _COLLOQUIAL_MARKERS_RE.search(text):
        return Register.COLLOQUIAL
    if domain == "book":
        return Register.LITERARY
    return Register.FORMAL


def _pick_best_chat_model(installed: list[str], preferred: str = "") -> str | None:
    """Pick the best installed non-TranslateGemma chat model."""
    chat_models = [m for m in installed if not is_translategemma_model(m)]
    if not chat_models:
        return None
    chat_lower = {m.lower(): m for m in chat_models}

    order: list[str] = []
    if preferred and not is_translategemma_model(preferred):
        order.append(preferred)
    for item in _ANALYSIS_CHAT_MODELS:
        if item not in order:
            order.append(item)

    for cand in order:
        if cand.lower() in chat_lower:
            return chat_lower[cand.lower()]
    for cand in order:
        base = cand.split(":")[0].lower()
        for inst in chat_models:
            if inst.split(":")[0].lower() == base:
                return inst
    return chat_models[0]


def _parse_glossary_entries(raw: str, project_id: str, limit: int = 30) -> list[GlossaryEntry]:
    data = _extract_json_dict(raw)
    raw_entries = data.get("entries") or []
    entries: list[GlossaryEntry] = []
    seen: set[str] = set()
    if isinstance(raw_entries, list):
        for item in raw_entries:
            if not isinstance(item, dict):
                continue
            src = str(item.get("source_term") or "").strip()
            tgt = clean_translation_output(str(item.get("target_term") or "").strip())
            if not src or not tgt or src.lower() in seen:
                continue
            seen.add(src.lower())
            entries.append(
                GlossaryEntry(
                    source_term=src,
                    target_term=tgt,
                    note=str(item.get("note") or "").strip(),
                    project_id=project_id,
                )
            )
            if len(entries) >= limit:
                break
    return entries


class TranslationEngine:
    """Local-first async English-to-Persian translation engine."""

    def __init__(self, config: TranslationConfig | None = None) -> None:
        self.config = config.model_copy(deep=True) if config else TranslationConfig()
        self.storage = TranslationStorage(self.config.db_path)
        self._provider: BaseLLMProvider | None = None
        self._provider_key: tuple[Any, ...] | None = None
        self._ollama_models_cache: list[str] = []
        self._ollama_models_cache_ts: float = 0.0

    def _is_mt_provider(self) -> bool:
        return self.config.provider in _MT_PROVIDERS

    def _build_provider(self) -> BaseLLMProvider:
        key = (
            self.config.provider.value,
            self.config.ollama_base_url,
            self.config.api_base_url,
            self.config.api_key,
            self.config.gemini_api_key,
            self.config.libretranslate_url,
            self.config.libretranslate_api_key,
            self.config.deepl_api_key,
            self.config.deepl_base_url,
            self.config.timeout_seconds,
        )
        if self._provider is not None and self._provider_key == key:
            return self._provider

        if self.config.provider == ProviderType.OLLAMA:
            self._provider = OllamaProvider(
                base_url=self.config.ollama_base_url,
                timeout_seconds=self.config.timeout_seconds,
            )
        elif self.config.provider == ProviderType.OPENAI_COMPAT:
            self._provider = OpenAICompatProvider(
                base_url=self.config.api_base_url,
                api_key=self.config.api_key,
                timeout_seconds=self.config.timeout_seconds,
            )
        elif self.config.provider == ProviderType.GEMINI:
            self._provider = GeminiProvider(
                api_key=self.config.gemini_api_key,
                timeout_seconds=self.config.timeout_seconds,
            )
        elif self.config.provider == ProviderType.GOOGLE_TRANSLATE:
            self._provider = GoogleTranslateProvider(
                timeout_seconds=self.config.timeout_seconds,
            )
        elif self.config.provider == ProviderType.LIBRETRANSLATE:
            self._provider = LibreTranslateProvider(
                base_url=self.config.libretranslate_url,
                api_key=self.config.libretranslate_api_key,
                timeout_seconds=self.config.timeout_seconds,
            )
        elif self.config.provider == ProviderType.DEEPL:
            self._provider = DeepLProvider(
                api_key=self.config.deepl_api_key,
                base_url=self.config.deepl_base_url,
                timeout_seconds=self.config.timeout_seconds,
            )
        else:
            raise ValueError(f"Unsupported provider: {self.config.provider}")
        self._provider_key = key
        return self._provider

    def update_config(self, config: TranslationConfig) -> None:
        """Update runtime configuration, resetting provider or DB handle when needed."""
        old_db = self.config.db_path
        self.config = config.model_copy(deep=True)
        self._provider = None
        self._provider_key = None
        self._ollama_models_cache = []
        self._ollama_models_cache_ts = 0.0
        if self.config.db_path != old_db:
            self.storage.close()
            self.storage = TranslationStorage(self.config.db_path)

    async def aclose(self) -> None:
        """Close active HTTP clients and SQLite connection."""
        if self._provider is not None:
            await self._provider.aclose()
            self._provider = None
            self._provider_key = None
        self.storage.close()

    async def list_ollama_models(self, force_refresh: bool = False) -> list[str]:
        """Query local Ollama /api/tags with a 30s cache; returns [] if unreachable."""
        now = time.monotonic()
        if (
            not force_refresh
            and self._ollama_models_cache
            and (now - self._ollama_models_cache_ts) < 30.0
        ):
            return list(self._ollama_models_cache)

        ollama = OllamaProvider(
            base_url=self.config.ollama_base_url,
            timeout_seconds=min(self.config.timeout_seconds, 10.0),
        )
        try:
            models = await ollama.list_models()
            self._ollama_models_cache = list(models)
            self._ollama_models_cache_ts = time.monotonic()
            return models
        except Exception:
            return []
        finally:
            await ollama.aclose()

    async def get_runtime_status(self) -> list[dict[str, Any]]:
        """Return currently loaded Ollama models and GPU/CPU VRAM split from /api/ps."""
        if self.config.provider != ProviderType.OLLAMA:
            return []
        ollama = OllamaProvider(
            base_url=self.config.ollama_base_url,
            timeout_seconds=min(self.config.timeout_seconds, 5.0),
        )
        try:
            return await ollama.list_running_models()
        except Exception:
            return []
        finally:
            await ollama.aclose()

    async def resolve_available_model(
        self,
        preferred: str,
        fallback_order: list[str] | None = None,
    ) -> str:
        """Resolve preferred model against installed Ollama tags with graceful fallback."""
        if self.config.provider in _MT_PROVIDERS:
            return self.config.provider.value
        if self.config.provider != ProviderType.OLLAMA:
            if preferred:
                return preferred
            if self.config.provider == ProviderType.OPENAI_COMPAT:
                return self.config.api_model
            return self.config.gemini_model

        installed = await self.list_ollama_models()
        if not installed:
            return preferred

        candidates: list[str] = []
        for item in [preferred, *(fallback_order or _DEFAULT_OLLAMA_FALLBACKS)]:
            if item and item not in candidates:
                candidates.append(item)

        installed_lower = {m.lower(): m for m in installed}
        for cand in candidates:
            if cand.lower() in installed_lower:
                return installed_lower[cand.lower()]
        for cand in candidates:
            base = cand.split(":")[0].lower()
            for inst in installed:
                if inst.split(":")[0].lower() == base:
                    return inst
        return installed[0]

    async def resolve_analysis_model(self) -> str:
        """Select the best chat/reasoning model for glossary, QA repair, and explanation.

        Respects config.analysis_model when configured and not a TranslateGemma model,
        and avoids TranslateGemma whenever any chat model is installed on Ollama.
        """
        configured = self.config.analysis_model.strip()
        if configured and is_translategemma_model(configured):
            configured = ""

        if self.config.provider == ProviderType.OPENAI_COMPAT:
            return configured or self.config.api_model or self.config.primary_model
        if self.config.provider == ProviderType.GEMINI:
            return configured or self.config.gemini_model or self.config.primary_model
        if self.config.provider in _MT_PROVIDERS:
            if configured:
                return configured
            installed = await self.list_ollama_models()
            best = _pick_best_chat_model(installed)
            return best or self.config.provider.value

        installed = await self.list_ollama_models()
        if not installed:
            if configured:
                return configured
            if not is_translategemma_model(self.config.primary_model):
                return self.config.primary_model
            return _ANALYSIS_CHAT_MODELS[0]

        preferred = configured
        if not preferred and not is_translategemma_model(self.config.primary_model):
            preferred = self.config.primary_model

        best = _pick_best_chat_model(installed, preferred=preferred)
        if best is not None:
            return best
        return installed[0]

    async def _resolve_uncensored_model(self) -> str:
        return await self.resolve_available_model(
            self.config.uncensored_model,
            [
                "huihui_ai/qwen2.5-abliterate:14b",
                self.config.primary_model,
                "qwen2.5:14b",
                "aya-expanse:8b",
            ],
        )

    async def _select_models(self, request: TranslationRequest, use_two_pass: bool) -> tuple[str, str]:
        if self._is_mt_provider():
            name = self.config.provider.value
            return name, name

        if request.model_override:
            resolved = await self.resolve_available_model(request.model_override)
            return resolved, resolved

        if self.config.provider == ProviderType.OPENAI_COMPAT:
            m = self.config.api_model or self.config.primary_model
            return m, m
        if self.config.provider == ProviderType.GEMINI:
            m = self.config.gemini_model or self.config.primary_model
            return m, m

        polish_model = await self.resolve_available_model(
            self.config.primary_model,
            [
                self.config.primary_model,
                "gemma3:12b",
                "aya-expanse:8b",
                "qwen2.5:14b",
                self.config.fast_model,
                "qwen2.5:7b-instruct-q4_K_M",
            ],
        )
        if not use_two_pass:
            return polish_model, polish_model

        draft_model = await self.resolve_available_model(
            self.config.draft_model,
            [
                self.config.draft_model,
                self.config.primary_model,
                "gemma3:12b",
                "qwen2.5:14b",
                self.config.fast_model,
            ],
        )
        return draft_model, polish_model

    def _effective_register(self, request: TranslationRequest) -> Register:
        requested = request.register if request.register is not None else self.config.register
        if requested != Register.AUTO:
            return requested
        return _heuristic_register(request.text, request.domain)

    def _effective_genre_profile(self, request: TranslationRequest) -> GenreProfile:
        return (
            request.genre_profile
            if request.genre_profile is not None
            else self.config.genre_profile
        )

    async def _call_model(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        json_mode: bool = False,
    ) -> str:
        provider = self._build_provider()
        if isinstance(provider, OllamaProvider):
            return await provider.generate(
                model=model,
                messages=messages,
                temperature=self.config.temperature,
                json_mode=json_mode,
                num_ctx=self.config.ollama_num_ctx,
                keep_alive=self.config.ollama_keep_alive,
            )
        return await provider.generate(
            model=model,
            messages=messages,
            temperature=self.config.temperature,
            json_mode=json_mode,
        )

    async def _run_post_qa(
        self,
        *,
        source_text: str,
        translated_text: str,
        glossary: list[GlossaryEntry],
        register: Register,
        genre_profile: GenreProfile,
        active_model: str,
    ) -> tuple[str, list[str], bool]:
        """Run deterministic QA checks and, for LLMs, attempt one targeted repair if needed."""
        if not self.config.enable_post_qa:
            return translated_text, [], False

        issues = check_translation_quality(source_text, translated_text, glossary)
        if not issues or self._is_mt_provider():
            return translated_text, issues, False

        repair_model = (
            await self.resolve_analysis_model()
            if self.config.provider == ProviderType.OLLAMA
            else active_model
        )
        repair_msgs = build_qa_repair_messages(
            source_text=source_text,
            bad_translation=translated_text,
            issues=issues,
            register=register,
            genre_profile=genre_profile,
            glossary=glossary,
            custom_prompt_note=self.config.custom_prompt_note,
        )
        try:
            repaired = clean_translation_output(
                await self._call_model(model=repair_model, messages=repair_msgs)
            )
        except Exception:
            return translated_text, issues, False

        if repaired and not is_refusal(repaired, source_text):
            remaining = check_translation_quality(source_text, repaired, glossary)
            if len(remaining) < len(issues):
                return repaired, remaining, True
        return translated_text, issues, False

    async def translate(self, request: TranslationRequest) -> TranslationResult:
        """Translate a single text unit from English to Persian with cache, QA, and fallback."""
        started = time.perf_counter()
        detected_register = self._effective_register(request)
        genre_profile = self._effective_genre_profile(request)
        custom_note = self.config.custom_prompt_note

        if not request.text.strip():
            return TranslationResult(
                source_text=request.text,
                translated_text="",
                detected_register=detected_register,
                model_used=self.config.primary_model,
                provider_used=self.config.provider,
                two_pass_used=False,
            )

        is_mt = self._is_mt_provider()
        use_two_pass = (
            False
            if is_mt
            else (request.two_pass if request.two_pass is not None else self.config.two_pass)
        )
        window = self.config.context_window
        ctx_before = request.context_before[-window:] if window > 0 else []
        ctx_after = request.context_after[:window] if window > 0 else []

        draft_model, primary_model = await self._select_models(request, use_two_pass)
        glossary_hash = self.storage.get_glossary_hash(request.project_id)
        cache_key = build_cache_key(
            source_text=request.text,
            project_id=request.project_id,
            domain=request.domain,
            register=detected_register,
            model_name=f"{draft_model}->{primary_model}" if use_two_pass else primary_model,
            provider=self.config.provider,
            two_pass=use_two_pass,
            context_before=ctx_before,
            context_after=ctx_after,
            glossary_hash=glossary_hash,
            genre_profile=genre_profile.value,
            custom_prompt_note=custom_note,
        )

        if not request.force_refresh:
            cached = self.storage.get_cached_translation(cache_key)
            if cached is not None:
                return cached

        glossary = self.storage.get_glossary(request.project_id)
        used_uncensored = False
        draft_text: str | None = None
        final_model = primary_model

        if is_mt:
            raw_mt = await self._call_model(
                model=final_model,
                messages=[{"role": "user", "content": request.text}],
            )
            translated_text = clean_translation_output(raw_mt)
        elif use_two_pass:
            draft_messages = build_translation_messages(
                text=request.text,
                model_name=draft_model,
                register=detected_register,
                domain=request.domain,
                context_before=ctx_before,
                context_after=ctx_after,
                glossary=glossary,
                genre_profile=genre_profile,
                custom_prompt_note=custom_note,
            )
            raw_draft = await self._call_model(model=draft_model, messages=draft_messages)
            draft_text = clean_translation_output(raw_draft)

            if is_refusal(draft_text, request.text) and self.config.enable_uncensored_fallback:
                uncensored = await self._resolve_uncensored_model()
                retry_msgs = build_translation_messages(
                    text=request.text,
                    model_name=uncensored,
                    register=detected_register,
                    domain=request.domain,
                    context_before=ctx_before,
                    context_after=ctx_after,
                    glossary=glossary,
                    genre_profile=genre_profile,
                    custom_prompt_note=custom_note,
                )
                draft_text = clean_translation_output(
                    await self._call_model(model=uncensored, messages=retry_msgs)
                )
                used_uncensored = True
                final_model = uncensored

            polish_messages = build_polish_messages(
                source_text=request.text,
                draft_translation=draft_text,
                register=detected_register,
                domain=request.domain,
                context_before=ctx_before,
                glossary=glossary,
                genre_profile=genre_profile,
                custom_prompt_note=custom_note,
            )
            polished = clean_translation_output(
                await self._call_model(model=final_model, messages=polish_messages)
            )

            if is_refusal(polished, request.text) and self.config.enable_uncensored_fallback:
                uncensored = await self._resolve_uncensored_model()
                direct_msgs = build_translation_messages(
                    text=request.text,
                    model_name=uncensored,
                    register=detected_register,
                    domain=request.domain,
                    context_before=ctx_before,
                    context_after=ctx_after,
                    glossary=glossary,
                    genre_profile=genre_profile,
                    custom_prompt_note=custom_note,
                )
                polished = clean_translation_output(
                    await self._call_model(model=uncensored, messages=direct_msgs)
                )
                used_uncensored = True
                final_model = uncensored

            translated_text = polished
        else:
            messages = build_translation_messages(
                text=request.text,
                model_name=primary_model,
                register=detected_register,
                domain=request.domain,
                context_before=ctx_before,
                context_after=ctx_after,
                glossary=glossary,
                genre_profile=genre_profile,
                custom_prompt_note=custom_note,
            )
            translated_text = clean_translation_output(
                await self._call_model(model=primary_model, messages=messages)
            )
            if is_refusal(translated_text, request.text) and self.config.enable_uncensored_fallback:
                uncensored = await self._resolve_uncensored_model()
                fallback_msgs = build_translation_messages(
                    text=request.text,
                    model_name=uncensored,
                    register=detected_register,
                    domain=request.domain,
                    context_before=ctx_before,
                    context_after=ctx_after,
                    glossary=glossary,
                    genre_profile=genre_profile,
                    custom_prompt_note=custom_note,
                )
                translated_text = clean_translation_output(
                    await self._call_model(model=uncensored, messages=fallback_msgs)
                )
                used_uncensored = True
                final_model = uncensored

        translated_text, qa_warnings, qa_repaired = await self._run_post_qa(
            source_text=request.text,
            translated_text=translated_text,
            glossary=glossary,
            register=detected_register,
            genre_profile=genre_profile,
            active_model=final_model,
        )

        latency_ms = int((time.perf_counter() - started) * 1000)
        result = TranslationResult(
            source_text=request.text,
            translated_text=translated_text,
            detected_register=detected_register,
            model_used=final_model,
            provider_used=self.config.provider,
            two_pass_used=use_two_pass,
            draft_text=draft_text,
            used_uncensored_fallback=used_uncensored,
            from_cache=False,
            latency_ms=latency_ms,
            qa_warnings=qa_warnings,
            qa_repaired=qa_repaired,
        )
        self.storage.put_cached_translation(cache_key, request.project_id, request.domain, result)
        return result

    async def translate_two_pass_chunk(
        self,
        requests: list[TranslationRequest],
        on_progress: Callable[[int, TranslationResult], Awaitable[None]] | None = None,
    ) -> list[TranslationResult]:
        """Translate a chunk by running Pass 1 (draft) across all items before Pass 2 (polish).

        Eliminates per-paragraph VRAM model thrashing on Ollama when draft and primary models differ.
        """
        if not requests:
            return []

        results: list[TranslationResult | None] = [None] * len(requests)
        glossary_cache: dict[str, list[GlossaryEntry]] = {}
        pending: list[dict[str, Any]] = []
        window = self.config.context_window
        custom_note = self.config.custom_prompt_note
        is_mt = self._is_mt_provider()

        # Step 0: Resolve cache hits & empty strings first
        for idx, req in enumerate(requests):
            detected_register = self._effective_register(req)
            genre_profile = self._effective_genre_profile(req)
            if not req.text.strip():
                res = TranslationResult(
                    source_text=req.text,
                    translated_text="",
                    detected_register=detected_register,
                    model_used=self.config.primary_model,
                    provider_used=self.config.provider,
                    two_pass_used=False,
                )
                results[idx] = res
                if on_progress is not None:
                    await on_progress(idx, res)
                continue

            use_two_pass = (
                False
                if is_mt
                else (req.two_pass if req.two_pass is not None else self.config.two_pass)
            )
            ctx_before = req.context_before[-window:] if window > 0 else []
            ctx_after = req.context_after[:window] if window > 0 else []
            draft_model, primary_model = await self._select_models(req, use_two_pass)
            glossary_hash = self.storage.get_glossary_hash(req.project_id)
            cache_key = build_cache_key(
                source_text=req.text,
                project_id=req.project_id,
                domain=req.domain,
                register=detected_register,
                model_name=f"{draft_model}->{primary_model}" if use_two_pass else primary_model,
                provider=self.config.provider,
                two_pass=use_two_pass,
                context_before=ctx_before,
                context_after=ctx_after,
                glossary_hash=glossary_hash,
                genre_profile=genre_profile.value,
                custom_prompt_note=custom_note,
            )
            if not req.force_refresh:
                cached = self.storage.get_cached_translation(cache_key)
                if cached is not None:
                    results[idx] = cached
                    if on_progress is not None:
                        await on_progress(idx, cached)
                    continue

            if is_mt or not use_two_pass or draft_model == primary_model:
                res = await self.translate(req)
                results[idx] = res
                if on_progress is not None:
                    await on_progress(idx, res)
                continue

            if req.project_id not in glossary_cache:
                glossary_cache[req.project_id] = self.storage.get_glossary(req.project_id)
            pending.append(
                {
                    "idx": idx,
                    "req": req,
                    "started": time.perf_counter(),
                    "register": detected_register,
                    "genre_profile": genre_profile,
                    "ctx_before": ctx_before,
                    "ctx_after": ctx_after,
                    "draft_model": draft_model,
                    "primary_model": primary_model,
                    "cache_key": cache_key,
                    "glossary": glossary_cache[req.project_id],
                    "draft_text": "",
                    "used_uncensored": False,
                    "final_model": primary_model,
                }
            )

        # Pass 1: Run all drafts consecutively while draft_model stays resident in VRAM
        for item in pending:
            req = item["req"]
            draft_msgs = build_translation_messages(
                text=req.text,
                model_name=item["draft_model"],
                register=item["register"],
                domain=req.domain,
                context_before=item["ctx_before"],
                context_after=item["ctx_after"],
                glossary=item["glossary"],
                genre_profile=item["genre_profile"],
                custom_prompt_note=custom_note,
            )
            draft_text = clean_translation_output(
                await self._call_model(model=item["draft_model"], messages=draft_msgs)
            )
            if is_refusal(draft_text, req.text) and self.config.enable_uncensored_fallback:
                uncensored = await self._resolve_uncensored_model()
                retry_msgs = build_translation_messages(
                    text=req.text,
                    model_name=uncensored,
                    register=item["register"],
                    domain=req.domain,
                    context_before=item["ctx_before"],
                    context_after=item["ctx_after"],
                    glossary=item["glossary"],
                    genre_profile=item["genre_profile"],
                    custom_prompt_note=custom_note,
                )
                draft_text = clean_translation_output(
                    await self._call_model(model=uncensored, messages=retry_msgs)
                )
                item["used_uncensored"] = True
                item["final_model"] = uncensored
            item["draft_text"] = draft_text

        # Pass 2: Polish all items consecutively while primary_model stays resident in VRAM
        for item in pending:
            req = item["req"]
            polish_msgs = build_polish_messages(
                source_text=req.text,
                draft_translation=item["draft_text"],
                register=item["register"],
                domain=req.domain,
                context_before=item["ctx_before"],
                glossary=item["glossary"],
                genre_profile=item["genre_profile"],
                custom_prompt_note=custom_note,
            )
            polished = clean_translation_output(
                await self._call_model(model=item["final_model"], messages=polish_msgs)
            )
            if is_refusal(polished, req.text) and self.config.enable_uncensored_fallback:
                uncensored = await self._resolve_uncensored_model()
                direct_msgs = build_translation_messages(
                    text=req.text,
                    model_name=uncensored,
                    register=item["register"],
                    domain=req.domain,
                    context_before=item["ctx_before"],
                    context_after=item["ctx_after"],
                    glossary=item["glossary"],
                    genre_profile=item["genre_profile"],
                    custom_prompt_note=custom_note,
                )
                polished = clean_translation_output(
                    await self._call_model(model=uncensored, messages=direct_msgs)
                )
                item["used_uncensored"] = True
                item["final_model"] = uncensored

            polished, qa_warnings, qa_repaired = await self._run_post_qa(
                source_text=req.text,
                translated_text=polished,
                glossary=item["glossary"],
                register=item["register"],
                genre_profile=item["genre_profile"],
                active_model=item["final_model"],
            )

            latency_ms = int((time.perf_counter() - item["started"]) * 1000)
            res = TranslationResult(
                source_text=req.text,
                translated_text=polished,
                detected_register=item["register"],
                model_used=item["final_model"],
                provider_used=self.config.provider,
                two_pass_used=True,
                draft_text=item["draft_text"],
                used_uncensored_fallback=item["used_uncensored"],
                from_cache=False,
                latency_ms=latency_ms,
                qa_warnings=qa_warnings,
                qa_repaired=qa_repaired,
            )
            self.storage.put_cached_translation(
                item["cache_key"], req.project_id, req.domain, res
            )
            idx = item["idx"]
            results[idx] = res
            if on_progress is not None:
                await on_progress(idx, res)

        return [r for r in results if r is not None]

    async def translate_batch(
        self,
        requests: list[TranslationRequest],
        max_concurrency: int = 1,
    ) -> list[TranslationResult]:
        """Translate a list of requests, avoiding model thrashing for Ollama two-pass."""
        if not requests:
            return []
        if self.config.provider == ProviderType.OLLAMA and len(requests) > 1:
            any_two_pass = any(
                (r.two_pass if r.two_pass is not None else self.config.two_pass)
                for r in requests
            )
            if any_two_pass:
                return await self.translate_two_pass_chunk(requests)

        sem = asyncio.Semaphore(max(1, max_concurrency))

        async def _run(req: TranslationRequest) -> TranslationResult:
            async with sem:
                return await self.translate(req)

        return list(await asyncio.gather(*(_run(req) for req in requests)))

    async def translate_subtitle_batch(
        self,
        cues: list[tuple[int, str]],
        project_id: str,
        context_before: list[str] = [],
        register: Register | None = None,
        model_override: str | None = None,
    ) -> dict[int, TranslationResult]:
        """Translate a contiguous slice of subtitle cues using sliding context."""
        results: dict[int, TranslationResult] = {}
        window = max(0, self.config.context_window)
        history = list(context_before)

        for pos, (cue_idx, cue_text) in enumerate(cues):
            upcoming = [text for _, text in cues[pos + 1 : pos + 1 + window]]
            req = TranslationRequest(
                text=cue_text,
                project_id=project_id,
                domain="subtitle",
                context_before=history[-window:] if window > 0 else [],
                context_after=upcoming,
                register=register,
                model_override=model_override,
            )
            res = await self.translate(req)
            results[cue_idx] = res
            history.append(cue_text)
        return results

    async def explain_line(
        self,
        text: str,
        context_before: list[str] = [],
        project_id: str = "default",
    ) -> LineExplanation:
        """Return natural/literal translations, register notes, and idioms for a line."""
        model = await self.resolve_analysis_model()
        glossary = self.storage.get_glossary(project_id)
        messages = build_explain_messages(
            text=text,
            context_before=context_before[-self.config.context_window :]
            if self.config.context_window > 0
            else [],
            glossary=glossary,
        )
        raw = await self._call_model(model=model, messages=messages, json_mode=True)
        data = _extract_json_dict(raw)

        idioms_raw = data.get("idioms_and_slang") or []
        idioms: list[dict[str, str]] = []
        if isinstance(idioms_raw, list):
            for item in idioms_raw:
                if isinstance(item, dict):
                    idioms.append({str(k): str(v) for k, v in item.items()})

        natural = str(data.get("natural_translation") or "").strip()
        if not natural:
            natural = clean_translation_output(raw)
        literal = str(data.get("literal_translation") or natural).strip()
        note = str(data.get("register_note") or "").strip()

        return LineExplanation(
            source_text=text,
            natural_translation=natural,
            literal_translation=literal,
            register_note=note,
            idioms_and_slang=idioms,
            model_used=model,
        )

    async def detect_register(
        self,
        sample_texts: list[str],
        domain: str = "general",
    ) -> Register:
        """Classify dominant register for a list of sample texts."""
        non_empty = [s.strip() for s in sample_texts if s.strip()]
        if not non_empty:
            return _heuristic_register("", domain)
        if self._is_mt_provider():
            return _heuristic_register("\n".join(non_empty), domain)

        model = await self.resolve_available_model(
            self.config.fast_model,
            [self.config.fast_model, self.config.primary_model, "aya-expanse:8b", "gemma3:12b"],
        )
        if is_translategemma_model(model):
            model = await self.resolve_analysis_model()
        messages = build_register_detection_messages(non_empty[:10], domain)
        try:
            raw = await self._call_model(model=model, messages=messages, json_mode=True)
            data = _extract_json_dict(raw)
            label = str(data.get("register", "")).strip().lower()
            for reg in (Register.COLLOQUIAL, Register.LITERARY, Register.TECHNICAL, Register.FORMAL):
                if reg.value == label or reg.value in raw.lower():
                    return reg
        except Exception:
            pass
        return _heuristic_register("\n".join(non_empty), domain)

    async def extract_glossary_suggestions(
        self,
        text: str,
        project_id: str,
        blocks_text: list[str] | None = None,
    ) -> list[GlossaryEntry]:
        """Extract candidate worldbuilding terms, coined words, and entities from text/book blocks."""
        source_blocks = (
            blocks_text
            if blocks_text is not None
            else [p for p in text.split("\n") if p.strip()]
        )
        effective_text = text.strip() or "\n".join(source_blocks[:25])[:6000]
        if not effective_text and not source_blocks:
            return []

        candidates = mine_book_term_candidates(source_blocks, max_candidates=40)
        candidates_block = format_mined_candidates_for_prompt(candidates)

        if not self._is_mt_provider():
            model = await self.resolve_analysis_model()
            messages = build_glossary_extraction_messages(
                effective_text,
                candidates_block=candidates_block,
            )
            raw = await self._call_model(model=model, messages=messages, json_mode=True)
            entries = _parse_glossary_entries(raw, project_id, limit=30)
            if not entries and candidates:
                compact_lines = [
                    "Translate the top glossary terms below into Persian and return valid JSON under the key 'entries':",
                    *[f"- {c['term']} ({c['kind']}, {c['count']}x)" for c in candidates[:20]],
                ]
                retry_msgs = build_glossary_extraction_messages(
                    "",
                    candidates_block="\n".join(compact_lines),
                )
                retry_raw = await self._call_model(model=model, messages=retry_msgs, json_mode=True)
                entries = _parse_glossary_entries(retry_raw, project_id, limit=30)
            return entries

        # Non-LLM MT provider: prefer local Ollama chat model if available for curation
        installed = await self.list_ollama_models()
        ollama_chat = _pick_best_chat_model(
            installed,
            preferred=(
                self.config.analysis_model
                if self.config.analysis_model and not is_translategemma_model(self.config.analysis_model)
                else ""
            ),
        )
        if ollama_chat:
            ollama = OllamaProvider(
                base_url=self.config.ollama_base_url,
                timeout_seconds=self.config.timeout_seconds,
            )
            try:
                messages = build_glossary_extraction_messages(
                    effective_text,
                    candidates_block=candidates_block,
                )
                raw = await ollama.generate(
                    model=ollama_chat,
                    messages=messages,
                    temperature=self.config.temperature,
                    json_mode=True,
                    num_ctx=self.config.ollama_num_ctx,
                    keep_alive=self.config.ollama_keep_alive,
                )
                entries = _parse_glossary_entries(raw, project_id, limit=30)
                if entries:
                    return entries
            except Exception:
                pass
            finally:
                await ollama.aclose()

        # Fallback: translate top 20 mined candidates via the active MT provider
        top_candidates = candidates[:20]
        if not top_candidates:
            return []
        entries: list[GlossaryEntry] = []
        for cand in top_candidates:
            term = str(cand.get("term") or "").strip()
            if not term:
                continue
            raw_tgt = await self._call_model(
                model=self.config.provider.value,
                messages=[{"role": "user", "content": term}],
            )
            tgt = clean_translation_output(raw_tgt)
            if tgt:
                entries.append(
                    GlossaryEntry(
                        source_term=term,
                        target_term=tgt,
                        note=f"{cand.get('kind', 'term')} (x{cand.get('count', 1)})",
                        project_id=project_id,
                    )
                )
        return entries

    async def health_check(self) -> dict[str, Any]:
        """Check configured provider reachability and available models."""
        provider = self._build_provider()
        status = await provider.health_check()
        status["configured_primary_model"] = self.config.primary_model
        status["db_path"] = self.config.db_path
        return status

    def get_glossary(self, project_id: str) -> list[GlossaryEntry]:
        """List all glossary entries for a project."""
        return self.storage.get_glossary(project_id)

    def upsert_glossary_entry(self, entry: GlossaryEntry) -> None:
        """Create or update a glossary entry."""
        self.storage.upsert_glossary_entry(entry)

    def delete_glossary_entry(self, project_id: str, source_term: str) -> None:
        """Remove a glossary entry."""
        self.storage.delete_glossary_entry(project_id, source_term)

    def record_user_edit(
        self,
        source_text: str,
        edited_translation: str,
        project_id: str,
        domain: str,
        register: Register,
        original_translation: str = "",
        context_before: list[str] = [],
    ) -> int:
        """Record a user-corrected translation into SQLite golden_pairs."""
        return self.storage.record_golden_pair(
            source_text=source_text,
            edited_translation=edited_translation,
            project_id=project_id,
            domain=domain,
            register=register,
            original_translation=original_translation,
            context_before=context_before,
        )

    def export_golden_dataset(self, output_jsonl: str, min_quality: int = 1) -> int:
        """Export golden pairs to JSONL for QLoRA fine-tuning."""
        return self.storage.export_golden_dataset(output_jsonl, min_quality=min_quality)
