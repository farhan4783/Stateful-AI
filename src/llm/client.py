"""Unified async LLM client supporting streaming across Gemini, OpenAI, Anthropic, Ollama, and Demo."""

from __future__ import annotations

import asyncio
import json
import random
from dataclasses import dataclass
from typing import AsyncIterator

import httpx

from src.config import get_setting
from src.engine.state_machine import AffectiveState, Stimulus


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


class UnifiedLLMClient:
    """Async adapter across frontier LLM APIs and built-in expressive Demo responder."""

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
            return await self._call_gemini(system_prompt, messages, config)
        if provider == "openai":
            return await self._call_openai(system_prompt, messages, config)
        if provider == "anthropic":
            return await self._call_anthropic(system_prompt, messages, config)
        if provider == "ollama":
            return await self._call_ollama(system_prompt, messages, config)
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

    async def _call_gemini(
        self, system_prompt: str, messages: list[dict[str, str]], config: LLMConfig
    ) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{config.model}:generateContent?key={config.api_key}"
        )
        contents = [
            {
                "role": "model" if msg["role"] == "assistant" else "user",
                "parts": [{"text": msg["content"]}],
            }
            for msg in messages
        ]
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {"temperature": config.temperature, "maxOutputTokens": 600},
        }
        async with httpx.AsyncClient(timeout=45.0) as client:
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
        contents = [
            {
                "role": "model" if msg["role"] == "assistant" else "user",
                "parts": [{"text": msg["content"]}],
            }
            for msg in messages
        ]
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {"temperature": config.temperature, "maxOutputTokens": 600},
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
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
            "max_tokens": 600,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
        }
        headers = {"Authorization": f"Bearer {config.api_key}", "Content-Type": "application/json"}
        async with httpx.AsyncClient(timeout=45.0) as client:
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
            "max_tokens": 600,
            "stream": True,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
        }
        headers = {"Authorization": f"Bearer {config.api_key}", "Content-Type": "application/json"}
        async with httpx.AsyncClient(timeout=60.0) as client:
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
            "max_tokens": 600,
            "temperature": config.temperature,
            "system": system_prompt,
            "messages": messages,
        }
        async with httpx.AsyncClient(timeout=45.0) as client:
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
            "max_tokens": 600,
            "temperature": config.temperature,
            "stream": True,
            "system": system_prompt,
            "messages": messages,
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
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
        async with httpx.AsyncClient(timeout=60.0) as client:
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
        async with httpx.AsyncClient(timeout=60.0) as client:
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
        """Context- and memory-aware local simulator for testing PAD transitions without API keys."""
        last_user = messages[-1]["content"].strip() if messages else ""
        lower = last_user.lower()
        archetype = state.archetype_key if state else "chill"
        intent = stimulus.intent if stimulus else "casual"
        rapport = state.rapport if state else 0.25

        if intent == "serious" or (stimulus and not stimulus.is_casual):
            return (
                "Got it — shifting out of casual mode for a sec so we stay sharp. "
                "Break down the exact constraint or error you're hitting, and we can tackle it step by step. "
                "(Tip: add a Gemini, OpenAI, Claude, or Ollama key in Settings for full live reasoning!)"
            )

        if "my name is " in lower:
            name = last_user.split("my name is ", 1)[-1].split()[0].strip(".,!?")
            return f"oh nice to actually meet you {name}! gonna remember that 😌 what are you up to today?"

        if ("remember" in lower or "who am i" in lower) and memories:
            return f"of course I remember — {memories[0].replace('User mentioned: ', '')} 👀"

        if archetype == "guarded" or intent == "hostile":
            return random.choice([
                "alright, chill. we can talk when you're not snapping at me 😐",
                "yeah, not really vibing with that tone. what's actually going on?",
                "okay. taking a step back for a second 😶",
            ])

        if archetype == "empathetic" or intent == "venting":
            return random.choice([
                "ugh no, I'm really sorry you're dealing with that 🫂 take a breather first — what happened?",
                "honestly that sounds exhausting 🥺 don't even try to fix everything tonight, just vent it out",
                "man that's actually so unfair 🤍 I'm right here if you just wanna talk through it",
            ])

        if archetype == "hyped" or intent == "hype":
            return random.choice([
                "WAIT NO WAY!! LETS GOOOO 🔥🥳 knew you were gonna pull it off!!",
                "BROOO THATS MASSIVE 😭🔥 celebrate properly tonight!!",
                "YESSS 🙌🔥 tell me literally everything, how did it feel??",
            ])

        if archetype == "playful" or intent == "banter":
            if rapport >= 0.5:
                return random.choice([
                    "nah you did NOT just say that with a straight face 💀👀",
                    "wait hold on let's unpack that chaos real quick 😭😏",
                    "okay main character energy, I see you 🙃👀",
                ])
            return random.choice([
                "wait what are you even plotting right now 👀💀",
                "lmaooo okay fair enough 😏",
            ])

        if any(g in lower for g in ["hi", "hey", "hello", "yo", "sup", "what's up", "whats up"]):
            return random.choice([
                "heyyy what's the vibe today? 😌",
                "yo! how's your day actually going? ☕",
                "hey you 🙂 what's on your mind?",
            ])

        if intent == "praise":
            return random.choice([
                "aww stoppp you're gonna make my mood meter max out 🥹",
                "always got your back fr 🙌😌",
            ])

        return random.choice([
            "wait yeah I actually get what you mean 😌 tell me more",
            "honestly that tracks ☕ how are you feeling about it though?",
            "okay wait that's lowkey interesting 👀 walk me through it",
        ])
