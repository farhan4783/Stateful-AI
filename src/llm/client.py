"""Unified async LLM client supporting streaming across Gemini, OpenAI, Anthropic, Ollama, and Demo."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import AsyncIterator, Awaitable, Callable, TypeVar

import httpx

from src.config import get_setting
from src.engine.state_machine import AffectiveState, Stimulus
from src.llm.smart_responder import generate_smart_demo_reply
from src.observability.telemetry import metrics

T = TypeVar("T")


class LLMProviderError(RuntimeError):
    """Normalized exception across Gemini, OpenAI, Anthropic, and Ollama adapters."""

    def __init__(self, provider: str, message: str, status_code: int | None = None) -> None:
        self.provider = provider
        self.status_code = status_code
        super().__init__(f"[{provider}] {message}")


@dataclass
class LLMConfig:
    provider: str = "demo"
    model: str = ""
    api_key: str = ""
    base_url: str = ""
    temperature: float = 0.85

    @classmethod
    def from_env_and_overrides(
        cls,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> LLMConfig:
        chosen_provider = (provider or get_setting("AFFECTIVE_PROVIDER", "demo")).lower()
        chosen_model = model or get_setting("AFFECTIVE_MODEL", "")
        chosen_key = api_key or ""
        chosen_url = base_url or ""

        if not chosen_key:
            if chosen_provider == "gemini":
                chosen_key = get_setting("GEMINI_API_KEY") or get_setting("GOOGLE_API_KEY")
            elif chosen_provider == "openai":
                chosen_key = get_setting("OPENAI_API_KEY")
            elif chosen_provider == "anthropic":
                chosen_key = get_setting("ANTHROPIC_API_KEY")

        if chosen_provider == "ollama" and not chosen_url:
            chosen_url = get_setting("OLLAMA_BASE_URL", "http://localhost:11434")

        default_models = {
            "gemini": "gemini-2.0-flash",
            "openai": "gpt-4o-mini",
            "anthropic": "claude-3-5-sonnet-latest",
            "ollama": "qwen2.5:14b",
            "demo": "aura-affective-sim-v2",
        }
        if not chosen_model:
            chosen_model = default_models.get(chosen_provider, "aura-affective-sim-v2")

        if chosen_provider in {"gemini", "openai", "anthropic"} and not chosen_key:
            chosen_provider = "demo"
            chosen_model = "aura-affective-sim-v2 (fallback: missing API key)"

        return cls(
            provider=chosen_provider,
            model=chosen_model,
            api_key=chosen_key,
            base_url=chosen_url,
        )


class ProviderCircuitBreaker:
    """Prevents cascading latency by short-circuiting repeatedly failing upstream providers."""

    def __init__(self, failure_threshold: int = 5, cooldown_seconds: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._failures: dict[str, int] = {}
        self._opened_until: dict[str, float] = {}

    def ensure_closed(self, provider: str) -> None:
        until = self._opened_until.get(provider, 0.0)
        now = time.monotonic()
        if until > now:
            remaining = round(until - now, 1)
            raise LLMProviderError(
                provider,
                f"Circuit breaker open after repeated failures (retry in {remaining}s)",
                status_code=503,
            )
        if until:
            self._opened_until.pop(provider, None)
            self._failures[provider] = 0

    def record_success(self, provider: str) -> None:
        self._failures[provider] = 0
        self._opened_until.pop(provider, None)

    def record_failure(self, provider: str) -> None:
        count = self._failures.get(provider, 0) + 1
        self._failures[provider] = count
        if count >= self.failure_threshold:
            self._opened_until[provider] = time.monotonic() + self.cooldown_seconds

    def snapshot(self) -> dict[str, bool]:
        now = time.monotonic()
        providers = ["demo", "openai", "gemini", "anthropic", "ollama"]
        return {p: self._opened_until.get(p, 0.0) > now for p in providers}


class UnifiedLLMClient:
    """Async adapter with connection pooling, circuit breaker, and exponential-backoff retries."""

    RETRYABLE_STATUSES = {429, 500, 502, 503, 504}
    _shared_client: httpx.AsyncClient | None = None
    _circuit_breaker = ProviderCircuitBreaker()

    @classmethod
    def circuit_breaker_snapshot(cls) -> dict[str, bool]:
        return cls._circuit_breaker.snapshot()

    @classmethod
    def get_http_client(cls) -> httpx.AsyncClient:
        if cls._shared_client is None or cls._shared_client.is_closed:
            cls._shared_client = httpx.AsyncClient(
                timeout=httpx.Timeout(connect=10.0, read=60.0, write=15.0, pool=10.0),
                limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
            )
        return cls._shared_client

    @classmethod
    async def close_http_client(cls) -> None:
        if cls._shared_client is not None and not cls._shared_client.is_closed:
            await cls._shared_client.aclose()
            cls._shared_client = None

    async def _with_retry(
        self,
        provider: str,
        op: Callable[[], Awaitable[T]],
        max_attempts: int = 3,
    ) -> T:
        self._circuit_breaker.ensure_closed(provider)
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                result = await op()
                self._circuit_breaker.record_success(provider)
                return result
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                last_exc = exc
                if status not in self.RETRYABLE_STATUSES or attempt == max_attempts:
                    if status in self.RETRYABLE_STATUSES:
                        self._circuit_breaker.record_failure(provider)
                    raise LLMProviderError(
                        provider, f"HTTP {status}: {exc.response.text[:240]}", status_code=status
                    ) from exc
            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                last_exc = exc
                if attempt == max_attempts:
                    self._circuit_breaker.record_failure(provider)
                    raise LLMProviderError(provider, f"Network/timeout error: {exc}") from exc
            metrics.record_retry()
            await asyncio.sleep(0.35 * (2 ** (attempt - 1)))
        self._circuit_breaker.record_failure(provider)
        raise LLMProviderError(provider, f"Failed after retries: {last_exc}")

    async def generate(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        config: LLMConfig,
        state: AffectiveState | None = None,
        stimulus: Stimulus | None = None,
        memories: list[str] | None = None,
    ) -> str:
        provider = config.provider.lower()
        if provider == "gemini":
            return await self._with_retry("gemini", lambda: self._call_gemini(system_prompt, messages, config))
        if provider == "openai":
            return await self._with_retry("openai", lambda: self._call_openai(system_prompt, messages, config))
        if provider == "anthropic":
            return await self._with_retry("anthropic", lambda: self._call_anthropic(system_prompt, messages, config))
        if provider == "ollama":
            return await self._with_retry("ollama", lambda: self._call_ollama(system_prompt, messages, config))
        return self._demo_response(messages, state, stimulus, memories)

    async def stream_generate(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        config: LLMConfig,
        state: AffectiveState | None = None,
        stimulus: Stimulus | None = None,
        memories: list[str] | None = None,
    ) -> AsyncIterator[str]:
        """Yield tokens natively for cloud/Ollama providers or smoothly in Demo mode."""
        provider = config.provider.lower()
        if provider == "openai":
            async for chunk in self._stream_openai(system_prompt, messages, config):
                yield chunk
            return
        if provider == "gemini":
            async for chunk in self._stream_gemini(system_prompt, messages, config):
                yield chunk
            return
        if provider == "anthropic":
            async for chunk in self._stream_anthropic(system_prompt, messages, config):
                yield chunk
            return
        if provider == "ollama":
            async for chunk in self._stream_ollama(system_prompt, messages, config):
                yield chunk
            return

        full_text = self._demo_response(messages, state, stimulus, memories)
        words = full_text.split(" ")
        for idx, word in enumerate(words):
            yield word + (" " if idx < len(words) - 1 else "")
            await asyncio.sleep(0.015)

    @staticmethod
    def _normalize_alternation(messages: list[dict[str, str]]) -> list[dict[str, str]]:
        """Merge consecutive same-role messages and ensure history starts with 'user'."""
        merged: list[dict[str, str]] = []
        for m in messages:
            role = "assistant" if m.get("role") == "assistant" else "user"
            content = (m.get("content") or "").strip()
            if not content:
                continue
            if not merged and role != "user":
                continue
            if merged and merged[-1]["role"] == role:
                merged[-1]["content"] = f"{merged[-1]['content']}\n{content}"
            else:
                merged.append({"role": role, "content": content})
        return merged

    async def _call_gemini(
        self, system_prompt: str, messages: list[dict[str, str]], config: LLMConfig
    ) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{config.model}:generateContent?key={config.api_key}"
        )
        normalized = self._normalize_alternation(messages)
        contents = [
            {
                "role": "model" if msg["role"] == "assistant" else "user",
                "parts": [{"text": msg["content"]}],
            }
            for msg in normalized
        ]
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {"temperature": config.temperature, "maxOutputTokens": 1200},
        }
        client = self.get_http_client()
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            return "hmm my brain blanked for a sec, say that again? 👀"
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip()

    async def _stream_gemini(
        self, system_prompt: str, messages: list[dict[str, str]], config: LLMConfig
    ) -> AsyncIterator[str]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{config.model}:streamGenerateContent?alt=sse&key={config.api_key}"
        )
        normalized = self._normalize_alternation(messages)
        contents = [
            {
                "role": "model" if msg["role"] == "assistant" else "user",
                "parts": [{"text": msg["content"]}],
            }
            for msg in normalized
        ]
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {"temperature": config.temperature, "maxOutputTokens": 1200},
        }
        client = self.get_http_client()
        async with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                data = json.loads(raw)
                for cand in data.get("candidates", []):
                    for part in cand.get("content", {}).get("parts", []):
                        txt = part.get("text", "")
                        if txt:
                            yield txt

    async def _call_openai(
        self, system_prompt: str, messages: list[dict[str, str]], config: LLMConfig
    ) -> str:
        base = config.base_url.rstrip("/") if config.base_url else "https://api.openai.com/v1"
        url = f"{base}/chat/completions"
        payload = {
            "model": config.model,
            "temperature": config.temperature,
            "max_tokens": 1200,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
        }
        headers = {"Authorization": f"Bearer {config.api_key}", "Content-Type": "application/json"}
        client = self.get_http_client()
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    async def _stream_openai(
        self, system_prompt: str, messages: list[dict[str, str]], config: LLMConfig
    ) -> AsyncIterator[str]:
        base = config.base_url.rstrip("/") if config.base_url else "https://api.openai.com/v1"
        url = f"{base}/chat/completions"
        payload = {
            "model": config.model,
            "temperature": config.temperature,
            "max_tokens": 1200,
            "stream": True,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
        }
        headers = {"Authorization": f"Bearer {config.api_key}", "Content-Type": "application/json"}
        client = self.get_http_client()
        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                chunk = json.loads(raw)
                delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content")
                if delta:
                    yield delta

    async def _call_anthropic(
        self, system_prompt: str, messages: list[dict[str, str]], config: LLMConfig
    ) -> str:
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": config.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": config.model,
            "max_tokens": 1200,
            "temperature": config.temperature,
            "system": system_prompt,
            "messages": self._normalize_alternation(messages),
        }
        client = self.get_http_client()
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        blocks = data.get("content", [])
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()

    async def _stream_anthropic(
        self, system_prompt: str, messages: list[dict[str, str]], config: LLMConfig
    ) -> AsyncIterator[str]:
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": config.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": config.model,
            "max_tokens": 1200,
            "temperature": config.temperature,
            "stream": True,
            "system": system_prompt,
            "messages": self._normalize_alternation(messages),
        }
        client = self.get_http_client()
        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw:
                    continue
                evt = json.loads(raw)
                if evt.get("type") == "content_block_delta":
                    txt = evt.get("delta", {}).get("text", "")
                    if txt:
                        yield txt

    async def _call_ollama(
        self, system_prompt: str, messages: list[dict[str, str]], config: LLMConfig
    ) -> str:
        base = config.base_url.rstrip("/") or "http://localhost:11434"
        url = f"{base}/api/chat"
        payload = {
            "model": config.model,
            "stream": False,
            "options": {"temperature": config.temperature},
            "messages": [{"role": "system", "content": system_prompt}, *messages],
        }
        client = self.get_http_client()
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data.get("message", {}).get("content", "").strip()

    async def _stream_ollama(
        self, system_prompt: str, messages: list[dict[str, str]], config: LLMConfig
    ) -> AsyncIterator[str]:
        base = config.base_url.rstrip("/") or "http://localhost:11434"
        url = f"{base}/api/chat"
        payload = {
            "model": config.model,
            "stream": True,
            "options": {"temperature": config.temperature},
            "messages": [{"role": "system", "content": system_prompt}, *messages],
        }
        client = self.get_http_client()
        async with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                data = json.loads(line)
                txt = data.get("message", {}).get("content", "")
                if txt:
                    yield txt

    @staticmethod
    def _demo_response(
        messages: list[dict[str, str]],
        state: AffectiveState | None,
        stimulus: Stimulus | None,
        memories: list[str] | None = None,
    ) -> str:
        """Context-, math-, knowledge-, and memory-aware local responder."""
        return generate_smart_demo_reply(
            messages=messages, state=state, stimulus=stimulus, memories=memories
        )
