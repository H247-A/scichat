"""Provider-agnostic LLM interface.

All LLM calls in the codebase go through `complete()`. Switching providers
is a one-env-var change. This keeps the cost of swapping vendors low and
is itself a demonstrable engineering choice.
"""
from __future__ import annotations

import logging
from typing import Protocol

from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import settings

log = logging.getLogger(__name__)


class LLMClient(Protocol):
    def complete(self, system: str, user: str, temperature: float = 0.0, max_tokens: int = 1024) -> str: ...


class GroqClient:
    def __init__(self) -> None:
        from groq import Groq
        if not settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not set")
        self._client = Groq(api_key=settings.groq_api_key)
        self._model = settings.groq_model

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    def complete(self, system: str, user: str, temperature: float = 0.0, max_tokens: int = 1024) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content or ""


class OpenAIClient:
    def __init__(self) -> None:
        from openai import OpenAI
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self._client = OpenAI(api_key=settings.openai_api_key)
        self._model = settings.openai_model

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    def complete(self, system: str, user: str, temperature: float = 0.0, max_tokens: int = 1024) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content or ""


class AnthropicClient:
    def __init__(self) -> None:
        from anthropic import Anthropic
        if not settings.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self._client = Anthropic(api_key=settings.anthropic_api_key)
        self._model = settings.anthropic_model

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    def complete(self, system: str, user: str, temperature: float = 0.0, max_tokens: int = 1024) -> str:
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        # Anthropic returns a list of content blocks; concatenate text blocks.
        return "".join(block.text for block in resp.content if hasattr(block, "text"))


class OllamaClient:
    """Local inference via Ollama. No API key needed, but user must run Ollama."""

    def __init__(self) -> None:
        import httpx
        self._http = httpx.Client(base_url=settings.ollama_base_url, timeout=60.0)
        self._model = settings.ollama_model

    def complete(self, system: str, user: str, temperature: float = 0.0, max_tokens: int = 1024) -> str:
        r = self._http.post(
            "/api/chat",
            json={
                "model": self._model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": temperature, "num_predict": max_tokens},
                "stream": False,
            },
        )
        r.raise_for_status()
        return r.json()["message"]["content"]


_CLIENTS: dict[str, type[LLMClient]] = {
    "groq": GroqClient,
    "openai": OpenAIClient,
    "anthropic": AnthropicClient,
    "ollama": OllamaClient,
}


_cached_client: LLMClient | None = None


def get_llm() -> LLMClient:
    """Return a cached LLM client for the configured provider."""
    global _cached_client
    if _cached_client is not None:
        return _cached_client

    provider = settings.llm_provider.lower()
    if provider not in _CLIENTS:
        raise ValueError(f"Unknown LLM provider: {provider}. Options: {list(_CLIENTS)}")
    log.info("initializing LLM provider=%s", provider)
    _cached_client = _CLIENTS[provider]()
    return _cached_client
