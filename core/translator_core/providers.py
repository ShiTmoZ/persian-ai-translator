"""Async HTTP translation providers for LLMs and machine-translation backends."""

from __future__ import annotations

import asyncio
import re
from abc import ABC, abstractmethod
from typing import Any

import httpx

from translator_core.prompts import normalize_persian_chars


class ProviderError(RuntimeError):
    """Raised when an LLM provider returns an HTTP or payload error."""


class BaseLLMProvider(ABC):
    """Abstract async chat-completion provider."""

    @abstractmethod
    async def generate(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.25,
        json_mode: bool = False,
    ) -> str:
        """Send chat messages and return assistant text."""

    @abstractmethod
    async def health_check(self) -> dict[str, Any]:
        """Verify provider reachability and return diagnostic metadata."""

    @abstractmethod
    async def aclose(self) -> None:
        """Release underlying HTTP client resources."""


class OllamaProvider(BaseLLMProvider):
    """Local Ollama REST provider via /api/tags and /api/chat."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        timeout_seconds: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    async def list_models(self) -> list[str]:
        """Return installed Ollama model names from GET /api/tags."""
        resp = await self._client.get(f"{self.base_url}/api/tags")
        resp.raise_for_status()
        data = resp.json()
        models = data.get("models", [])
        return [str(m["name"]) for m in models if isinstance(m, dict) and m.get("name")]

    async def list_running_models(self) -> list[dict[str, Any]]:
        """Return currently loaded Ollama models and GPU/CPU memory split from GET /api/ps."""
        resp = await self._client.get(f"{self.base_url}/api/ps")
        resp.raise_for_status()
        data = resp.json()
        models = data.get("models", [])
        out: list[dict[str, Any]] = []
        for m in models:
            if not isinstance(m, dict) or not m.get("name"):
                continue
            size_bytes = int(m.get("size") or 0)
            vram_bytes = int(m.get("size_vram") or 0)
            cpu_bytes = max(0, size_bytes - vram_bytes)
            gpu_percent = round(vram_bytes / size_bytes * 100) if size_bytes > 0 else 0
            out.append(
                {
                    "name": str(m["name"]),
                    "size_bytes": size_bytes,
                    "vram_bytes": vram_bytes,
                    "cpu_bytes": cpu_bytes,
                    "gpu_percent": gpu_percent,
                }
            )
        return out

    async def generate(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.25,
        json_mode: bool = False,
        num_ctx: int | None = None,
        keep_alive: str | None = None,
    ) -> str:
        options: dict[str, Any] = {"temperature": temperature}
        if num_ctx is not None:
            options["num_ctx"] = num_ctx
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if keep_alive:
            payload["keep_alive"] = keep_alive
        if json_mode:
            payload["format"] = "json"
        resp = await self._client.post(f"{self.base_url}/api/chat", json=payload)
        if resp.status_code >= 400:
            raise ProviderError(f"Ollama error {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        message = data.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise ProviderError(f"Unexpected Ollama response payload: {data}")
        return content

    async def health_check(self) -> dict[str, Any]:
        try:
            models = await self.list_models()
            return {"ok": True, "provider": "ollama", "base_url": self.base_url, "models": models}
        except Exception as exc:
            return {"ok": False, "provider": "ollama", "base_url": self.base_url, "error": str(exc), "models": []}

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _chunk_text_for_mt(text: str, max_chars: int = 4000) -> list[str]:
    """Split text into chunks <= max_chars along sentence boundaries when possible."""
    if len(text) <= max_chars:
        return [text]
    pieces = _SENTENCE_BOUNDARY_RE.split(text)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if not piece:
            continue
        if len(piece) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            for i in range(0, len(piece), max_chars):
                chunks.append(piece[i : i + max_chars])
            continue
        candidate = f"{current} {piece}".strip() if current else piece
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks or [text]


class GoogleTranslateProvider(BaseLLMProvider):
    """Free Google Translate unofficial GTX endpoint provider (EN -> FA)."""

    BASE_URL = "https://translate.googleapis.com/translate_a/single"

    def __init__(
        self,
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    async def _translate_chunk(self, chunk: str) -> str:
        resp = await self._client.get(
            self.BASE_URL,
            params={
                "client": "gtx",
                "sl": "en",
                "tl": "fa",
                "dt": "t",
                "q": chunk,
            },
        )
        if resp.status_code >= 400:
            raise ProviderError(f"Google Translate error {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        if not isinstance(data, list) or not data or not isinstance(data[0], list):
            raise ProviderError(f"Unexpected Google Translate response payload: {data}")
        segments = [
            seg[0]
            for seg in data[0]
            if isinstance(seg, list) and seg and isinstance(seg[0], str)
        ]
        return normalize_persian_chars("".join(segments))

    async def generate(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.25,
        json_mode: bool = False,
    ) -> str:
        text = messages[-1].get("content", "") if messages else ""
        if not text.strip():
            return ""
        chunks = _chunk_text_for_mt(text, max_chars=4000)
        translated_parts: list[str] = []
        for chunk in chunks:
            translated_parts.append(await self._translate_chunk(chunk))
        return " ".join(part.strip() for part in translated_parts if part.strip())

    async def health_check(self) -> dict[str, Any]:
        try:
            sample = await self._translate_chunk("hello")
            return {
                "ok": bool(sample.strip()),
                "provider": "google_translate",
                "sample": sample,
            }
        except Exception as exc:
            return {"ok": False, "provider": "google_translate", "error": str(exc)}

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class LibreTranslateProvider(BaseLLMProvider):
    """LibreTranslate / SimplyTranslate REST API provider (EN -> FA)."""

    def __init__(
        self,
        base_url: str = "https://libretranslate.com",
        api_key: str = "",
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = (base_url or "https://libretranslate.com").rstrip("/")
        self.api_key = api_key
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    async def generate(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.25,
        json_mode: bool = False,
    ) -> str:
        text = messages[-1].get("content", "") if messages else ""
        if not text.strip():
            return ""
        payload: dict[str, Any] = {
            "q": text,
            "source": "en",
            "target": "fa",
            "format": "text",
        }
        if self.api_key:
            payload["api_key"] = self.api_key
        resp = await self._client.post(f"{self.base_url}/translate", json=payload)
        if resp.status_code >= 400:
            raise ProviderError(f"LibreTranslate error {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        translated = data.get("translatedText")
        if not isinstance(translated, str):
            raise ProviderError(f"Unexpected LibreTranslate response payload: {data}")
        return normalize_persian_chars(translated)

    async def health_check(self) -> dict[str, Any]:
        try:
            resp = await self._client.get(f"{self.base_url}/languages")
            if resp.status_code >= 400:
                return {
                    "ok": False,
                    "provider": "libretranslate",
                    "base_url": self.base_url,
                    "status_code": resp.status_code,
                    "error": resp.text[:200],
                }
            langs = resp.json()
            has_fa = True
            if isinstance(langs, list):
                codes = {str(item.get("code", "")).lower() for item in langs if isinstance(item, dict)}
                if codes:
                    has_fa = "fa" in codes
            return {
                "ok": has_fa,
                "provider": "libretranslate",
                "base_url": self.base_url,
                "supports_fa": has_fa,
            }
        except Exception as exc:
            return {"ok": False, "provider": "libretranslate", "base_url": self.base_url, "error": str(exc)}

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class DeepLProvider(BaseLLMProvider):
    """DeepL REST API v2 provider (EN -> FA)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api-free.deepl.com",
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = (base_url or "https://api-free.deepl.com").rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"DeepL-Auth-Key {self.api_key}",
            "Content-Type": "application/json",
        }

    def _endpoint(self, path: str) -> str:
        if self.base_url.endswith("/v2"):
            return f"{self.base_url}/{path.lstrip('/')}"
        return f"{self.base_url}/v2/{path.lstrip('/')}"

    async def generate(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.25,
        json_mode: bool = False,
    ) -> str:
        if not self.api_key:
            raise ProviderError("DeepL API key is not configured.")
        text = messages[-1].get("content", "") if messages else ""
        if not text.strip():
            return ""
        payload = {
            "text": [text],
            "source_lang": "EN",
            "target_lang": "FA",
        }
        resp = await self._client.post(
            self._endpoint("translate"),
            headers=self._headers(),
            json=payload,
        )
        if resp.status_code >= 400:
            body_preview = resp.text[:300]
            if resp.status_code == 400 and ("target_lang" in body_preview.lower() or "fa" in body_preview.lower()):
                raise ProviderError(
                    f"DeepL rejected target_lang='FA' (Persian may not be supported on this DeepL endpoint/plan): {body_preview}"
                )
            raise ProviderError(f"DeepL API error {resp.status_code}: {body_preview}")
        data = resp.json()
        translations = data.get("translations") or []
        if not translations or not isinstance(translations[0], dict):
            raise ProviderError(f"Unexpected DeepL response payload: {data}")
        out = "".join(str(t.get("text", "")) for t in translations if isinstance(t, dict))
        return normalize_persian_chars(out)

    async def health_check(self) -> dict[str, Any]:
        if not self.api_key:
            return {"ok": False, "provider": "deepl", "error": "deepl_api_key is empty"}
        try:
            resp = await self._client.get(self._endpoint("usage"), headers=self._headers())
            return {
                "ok": resp.status_code < 400,
                "provider": "deepl",
                "base_url": self.base_url,
                "status_code": resp.status_code,
            }
        except Exception as exc:
            return {"ok": False, "provider": "deepl", "base_url": self.base_url, "error": str(exc)}

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class OpenAICompatProvider(BaseLLMProvider):
    """OpenAI-compatible /v1/chat/completions provider."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        timeout_seconds: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if "openrouter.ai" in self.base_url.lower():
            headers["X-Title"] = "EN-FA Translator"
        return headers

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    async def generate(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.25,
        json_mode: bool = False,
    ) -> str:
        if not self.base_url:
            raise ProviderError("OpenAI-compatible api_base_url is not configured.")
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        resp = await self._client.post(self._endpoint(), headers=self._headers(), json=payload)
        if resp.status_code >= 400:
            raise ProviderError(f"OpenAI-compatible API error {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(f"Empty choices in OpenAI-compatible response: {data}")
        content = (choices[0].get("message") or {}).get("content")
        if not isinstance(content, str):
            raise ProviderError(f"Missing content in OpenAI-compatible response: {data}")
        return content

    async def health_check(self) -> dict[str, Any]:
        if not self.base_url:
            return {"ok": False, "provider": "openai_compat", "error": "api_base_url is empty"}
        models_url = self.base_url.rstrip("/")
        if not models_url.endswith("/v1"):
            models_url = f"{models_url}/v1"
        try:
            resp = await self._client.get(f"{models_url}/models", headers=self._headers())
            return {
                "ok": resp.status_code < 400,
                "provider": "openai_compat",
                "status_code": resp.status_code,
            }
        except Exception as exc:
            return {"ok": False, "provider": "openai_compat", "error": str(exc)}

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _chunk_text_for_mt(text: str, max_chars: int = 4000) -> list[str]:
    """Split text into chunks <= max_chars along sentence boundaries when possible."""
    if len(text) <= max_chars:
        return [text]
    pieces = _SENTENCE_BOUNDARY_RE.split(text)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if not piece:
            continue
        if len(piece) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            for i in range(0, len(piece), max_chars):
                chunks.append(piece[i : i + max_chars])
            continue
        candidate = f"{current} {piece}".strip() if current else piece
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks or [text]


class GoogleTranslateProvider(BaseLLMProvider):
    """Free Google Translate unofficial GTX endpoint provider (EN -> FA)."""

    BASE_URL = "https://translate.googleapis.com/translate_a/single"

    def __init__(
        self,
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    async def _translate_chunk(self, chunk: str) -> str:
        resp = await self._client.get(
            self.BASE_URL,
            params={
                "client": "gtx",
                "sl": "en",
                "tl": "fa",
                "dt": "t",
                "q": chunk,
            },
        )
        if resp.status_code >= 400:
            raise ProviderError(f"Google Translate error {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        if not isinstance(data, list) or not data or not isinstance(data[0], list):
            raise ProviderError(f"Unexpected Google Translate response payload: {data}")
        segments = [
            seg[0]
            for seg in data[0]
            if isinstance(seg, list) and seg and isinstance(seg[0], str)
        ]
        return normalize_persian_chars("".join(segments))

    async def generate(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.25,
        json_mode: bool = False,
    ) -> str:
        text = messages[-1].get("content", "") if messages else ""
        if not text.strip():
            return ""
        chunks = _chunk_text_for_mt(text, max_chars=4000)
        translated_parts: list[str] = []
        for chunk in chunks:
            translated_parts.append(await self._translate_chunk(chunk))
        return " ".join(part.strip() for part in translated_parts if part.strip())

    async def health_check(self) -> dict[str, Any]:
        try:
            sample = await self._translate_chunk("hello")
            return {
                "ok": bool(sample.strip()),
                "provider": "google_translate",
                "sample": sample,
            }
        except Exception as exc:
            return {"ok": False, "provider": "google_translate", "error": str(exc)}

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class LibreTranslateProvider(BaseLLMProvider):
    """LibreTranslate / SimplyTranslate REST API provider (EN -> FA)."""

    def __init__(
        self,
        base_url: str = "https://libretranslate.com",
        api_key: str = "",
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = (base_url or "https://libretranslate.com").rstrip("/")
        self.api_key = api_key
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    async def generate(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.25,
        json_mode: bool = False,
    ) -> str:
        text = messages[-1].get("content", "") if messages else ""
        if not text.strip():
            return ""
        payload: dict[str, Any] = {
            "q": text,
            "source": "en",
            "target": "fa",
            "format": "text",
        }
        if self.api_key:
            payload["api_key"] = self.api_key
        resp = await self._client.post(f"{self.base_url}/translate", json=payload)
        if resp.status_code >= 400:
            raise ProviderError(f"LibreTranslate error {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        translated = data.get("translatedText")
        if not isinstance(translated, str):
            raise ProviderError(f"Unexpected LibreTranslate response payload: {data}")
        return normalize_persian_chars(translated)

    async def health_check(self) -> dict[str, Any]:
        try:
            resp = await self._client.get(f"{self.base_url}/languages")
            if resp.status_code >= 400:
                return {
                    "ok": False,
                    "provider": "libretranslate",
                    "base_url": self.base_url,
                    "status_code": resp.status_code,
                    "error": resp.text[:200],
                }
            langs = resp.json()
            has_fa = True
            if isinstance(langs, list):
                codes = {str(item.get("code", "")).lower() for item in langs if isinstance(item, dict)}
                if codes:
                    has_fa = "fa" in codes
            return {
                "ok": has_fa,
                "provider": "libretranslate",
                "base_url": self.base_url,
                "supports_fa": has_fa,
            }
        except Exception as exc:
            return {"ok": False, "provider": "libretranslate", "base_url": self.base_url, "error": str(exc)}

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class DeepLProvider(BaseLLMProvider):
    """DeepL REST API v2 provider (EN -> FA)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api-free.deepl.com",
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = (base_url or "https://api-free.deepl.com").rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"DeepL-Auth-Key {self.api_key}",
            "Content-Type": "application/json",
        }

    def _endpoint(self, path: str) -> str:
        if self.base_url.endswith("/v2"):
            return f"{self.base_url}/{path.lstrip('/')}"
        return f"{self.base_url}/v2/{path.lstrip('/')}"

    async def generate(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.25,
        json_mode: bool = False,
    ) -> str:
        if not self.api_key:
            raise ProviderError("DeepL API key is not configured.")
        text = messages[-1].get("content", "") if messages else ""
        if not text.strip():
            return ""
        payload = {
            "text": [text],
            "source_lang": "EN",
            "target_lang": "FA",
        }
        resp = await self._client.post(
            self._endpoint("translate"),
            headers=self._headers(),
            json=payload,
        )
        if resp.status_code >= 400:
            body_preview = resp.text[:300]
            if resp.status_code == 400 and ("target_lang" in body_preview.lower() or "fa" in body_preview.lower()):
                raise ProviderError(
                    f"DeepL rejected target_lang='FA' (Persian may not be supported on this DeepL endpoint/plan): {body_preview}"
                )
            raise ProviderError(f"DeepL API error {resp.status_code}: {body_preview}")
        data = resp.json()
        translations = data.get("translations") or []
        if not translations or not isinstance(translations[0], dict):
            raise ProviderError(f"Unexpected DeepL response payload: {data}")
        out = "".join(str(t.get("text", "")) for t in translations if isinstance(t, dict))
        return normalize_persian_chars(out)

    async def health_check(self) -> dict[str, Any]:
        if not self.api_key:
            return {"ok": False, "provider": "deepl", "error": "deepl_api_key is empty"}
        try:
            resp = await self._client.get(self._endpoint("usage"), headers=self._headers())
            return {
                "ok": resp.status_code < 400,
                "provider": "deepl",
                "base_url": self.base_url,
                "status_code": resp.status_code,
            }
        except Exception as exc:
            return {"ok": False, "provider": "deepl", "base_url": self.base_url, "error": str(exc)}

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class GeminiProvider(BaseLLMProvider):
    """Google Gemini Generative Language API provider."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(
        self,
        api_key: str,
        timeout_seconds: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    async def generate(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.25,
        json_mode: bool = False,
    ) -> str:
        if not self.api_key:
            raise ProviderError("Gemini API key is not configured.")
        system_chunks: list[str] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                system_chunks.append(content)
            else:
                gemini_role = "model" if role == "assistant" else "user"
                contents.append({"role": gemini_role, "parts": [{"text": content}]})

        generation_config: dict[str, Any] = {"temperature": temperature}
        if json_mode:
            generation_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_chunks:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_chunks)}]}

        url = f"{self.BASE_URL}/models/{model}:generateContent"
        resp: httpx.Response | None = None
        for attempt in range(3):
            resp = await self._client.post(url, params={"key": self.api_key}, json=payload)
            if resp.status_code not in (429, 500, 502, 503, 504) or attempt == 2:
                break
            await asyncio.sleep(1.5 * (attempt + 1))

        assert resp is not None
        if resp.status_code >= 400:
            raise ProviderError(f"Gemini API error {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise ProviderError(f"Gemini returned no candidates: {data}")
        parts = ((candidates[0].get("content") or {}).get("parts")) or []
        visible_parts = [
            p.get("text", "")
            for p in parts
            if isinstance(p, dict) and not p.get("thought")
        ]
        text = "".join(visible_parts).strip()
        if not text:
            text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
        if not text:
            raise ProviderError(f"Gemini candidate contained no text: {data}")
        return text

    async def health_check(self) -> dict[str, Any]:
        if not self.api_key:
            return {"ok": False, "provider": "gemini", "error": "gemini_api_key is empty"}
        try:
            resp = await self._client.get(f"{self.BASE_URL}/models", params={"key": self.api_key})
            return {"ok": resp.status_code < 400, "provider": "gemini", "status_code": resp.status_code}
        except Exception as exc:
            return {"ok": False, "provider": "gemini", "error": str(exc)}

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _chunk_text_for_mt(text: str, max_chars: int = 4000) -> list[str]:
    """Split text into chunks <= max_chars along sentence boundaries when possible."""
    if len(text) <= max_chars:
        return [text]
    pieces = _SENTENCE_BOUNDARY_RE.split(text)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if not piece:
            continue
        if len(piece) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            for i in range(0, len(piece), max_chars):
                chunks.append(piece[i : i + max_chars])
            continue
        candidate = f"{current} {piece}".strip() if current else piece
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks or [text]


class GoogleTranslateProvider(BaseLLMProvider):
    """Free Google Translate unofficial GTX endpoint provider (EN -> FA)."""

    BASE_URL = "https://translate.googleapis.com/translate_a/single"

    def __init__(
        self,
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    async def _translate_chunk(self, chunk: str) -> str:
        resp = await self._client.get(
            self.BASE_URL,
            params={
                "client": "gtx",
                "sl": "en",
                "tl": "fa",
                "dt": "t",
                "q": chunk,
            },
        )
        if resp.status_code >= 400:
            raise ProviderError(f"Google Translate error {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        if not isinstance(data, list) or not data or not isinstance(data[0], list):
            raise ProviderError(f"Unexpected Google Translate response payload: {data}")
        segments = [
            seg[0]
            for seg in data[0]
            if isinstance(seg, list) and seg and isinstance(seg[0], str)
        ]
        return normalize_persian_chars("".join(segments))

    async def generate(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.25,
        json_mode: bool = False,
    ) -> str:
        text = messages[-1].get("content", "") if messages else ""
        if not text.strip():
            return ""
        chunks = _chunk_text_for_mt(text, max_chars=4000)
        translated_parts: list[str] = []
        for chunk in chunks:
            translated_parts.append(await self._translate_chunk(chunk))
        return " ".join(part.strip() for part in translated_parts if part.strip())

    async def health_check(self) -> dict[str, Any]:
        try:
            sample = await self._translate_chunk("hello")
            return {
                "ok": bool(sample.strip()),
                "provider": "google_translate",
                "sample": sample,
            }
        except Exception as exc:
            return {"ok": False, "provider": "google_translate", "error": str(exc)}

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class LibreTranslateProvider(BaseLLMProvider):
    """LibreTranslate / SimplyTranslate REST API provider (EN -> FA)."""

    def __init__(
        self,
        base_url: str = "https://libretranslate.com",
        api_key: str = "",
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = (base_url or "https://libretranslate.com").rstrip("/")
        self.api_key = api_key
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    async def generate(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.25,
        json_mode: bool = False,
    ) -> str:
        text = messages[-1].get("content", "") if messages else ""
        if not text.strip():
            return ""
        payload: dict[str, Any] = {
            "q": text,
            "source": "en",
            "target": "fa",
            "format": "text",
        }
        if self.api_key:
            payload["api_key"] = self.api_key
        resp = await self._client.post(f"{self.base_url}/translate", json=payload)
        if resp.status_code >= 400:
            raise ProviderError(f"LibreTranslate error {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        translated = data.get("translatedText")
        if not isinstance(translated, str):
            raise ProviderError(f"Unexpected LibreTranslate response payload: {data}")
        return normalize_persian_chars(translated)

    async def health_check(self) -> dict[str, Any]:
        try:
            resp = await self._client.get(f"{self.base_url}/languages")
            if resp.status_code >= 400:
                return {
                    "ok": False,
                    "provider": "libretranslate",
                    "base_url": self.base_url,
                    "status_code": resp.status_code,
                    "error": resp.text[:200],
                }
            langs = resp.json()
            has_fa = True
            if isinstance(langs, list):
                codes = {str(item.get("code", "")).lower() for item in langs if isinstance(item, dict)}
                if codes:
                    has_fa = "fa" in codes
            return {
                "ok": has_fa,
                "provider": "libretranslate",
                "base_url": self.base_url,
                "supports_fa": has_fa,
            }
        except Exception as exc:
            return {"ok": False, "provider": "libretranslate", "base_url": self.base_url, "error": str(exc)}

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class DeepLProvider(BaseLLMProvider):
    """DeepL REST API v2 provider (EN -> FA)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api-free.deepl.com",
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = (base_url or "https://api-free.deepl.com").rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"DeepL-Auth-Key {self.api_key}",
            "Content-Type": "application/json",
        }

    def _endpoint(self, path: str) -> str:
        if self.base_url.endswith("/v2"):
            return f"{self.base_url}/{path.lstrip('/')}"
        return f"{self.base_url}/v2/{path.lstrip('/')}"

    async def generate(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.25,
        json_mode: bool = False,
    ) -> str:
        if not self.api_key:
            raise ProviderError("DeepL API key is not configured.")
        text = messages[-1].get("content", "") if messages else ""
        if not text.strip():
            return ""
        payload = {
            "text": [text],
            "source_lang": "EN",
            "target_lang": "FA",
        }
        resp = await self._client.post(
            self._endpoint("translate"),
            headers=self._headers(),
            json=payload,
        )
        if resp.status_code >= 400:
            body_preview = resp.text[:300]
            if resp.status_code == 400 and ("target_lang" in body_preview.lower() or "fa" in body_preview.lower()):
                raise ProviderError(
                    f"DeepL rejected target_lang='FA' (Persian may not be supported on this DeepL endpoint/plan): {body_preview}"
                )
            raise ProviderError(f"DeepL API error {resp.status_code}: {body_preview}")
        data = resp.json()
        translations = data.get("translations") or []
        if not translations or not isinstance(translations[0], dict):
            raise ProviderError(f"Unexpected DeepL response payload: {data}")
        out = "".join(str(t.get("text", "")) for t in translations if isinstance(t, dict))
        return normalize_persian_chars(out)

    async def health_check(self) -> dict[str, Any]:
        if not self.api_key:
            return {"ok": False, "provider": "deepl", "error": "deepl_api_key is empty"}
        try:
            resp = await self._client.get(self._endpoint("usage"), headers=self._headers())
            return {
                "ok": resp.status_code < 400,
                "provider": "deepl",
                "base_url": self.base_url,
                "status_code": resp.status_code,
            }
        except Exception as exc:
            return {"ok": False, "provider": "deepl", "base_url": self.base_url, "error": str(exc)}

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
