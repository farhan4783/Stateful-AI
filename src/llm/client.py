"""Unified async LLM client supporting Gemini, OpenAI, Anthropic, Ollama, and Demo mode."""

from __future__ import annotations

import asyncio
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
            "demo": "aura-affective-sim-v1",
        }
        if not chosen_model:
            chosen_model = default_models.get(chosen_provider, "aura-affective-sim-v1")

        # Automatic graceful fallback to demo if cloud provider selected without an API key
        if chosen_provider in {"gemini", "openai", "anthropic"} and not chosen_key:
            chosen_provider = "demo"
            chosen_model = "aura-affective-sim-v1 (fallback: missing API key)"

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
        return self._demo_response(messages, state, stimulus)

    async def stream_generate(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        config: LLMConfig,
        state: AffectiveState | None = None,
        stimulus: Stimulus | None = None,
    ) -> AsyncIterator[str]:
        """Yield response chunks smoothly (native or chunked fallback)."""
        full_text = await self.generate(
            system_prompt=system_prompt,
            messages=messages,
            config=config,
            state=state,
            stimulus=stimulus,
        )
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
        contents = []
        for msg in messages:
            role = "model" if msg["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": msg["content"]}]})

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

    @staticmethod
    def _demo_response(
        messages: list[dict[str, str]],
        state: AffectiveState | None,
        stimulus: Stimulus | None,
    ) -> str:
        """Context-aware local simulator so users can test PAD transitions without API keys."""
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

        if archetype == "guarded" or intent == "hostile":
            replies = [
                "alright, chill. we can talk when you're not snapping at me 😐",
                "yeah, not really vibing with that tone. what's actually going on?",
                "okay. taking a step back for a second 😶",
            ]
            return random.choice(replies)

        if archetype == "empathetic" or intent == "venting":
            replies = [
                "ugh no, I'm really sorry you're dealing with that 🫂 take a breather first — what happened?",
                "honestly that sounds exhausting 🥺 don't even try to fix everything tonight, just vent it out",
                "man that's actually so unfair 🤍 I'm right here if you just wanna talk through it",
            ]
            return random.choice(replies)

        if archetype == "hyped" or intent == "hype":
            replies = [
                "WAIT NO WAY!! LETS GOOOO 🔥🥳 knew you were gonna pull it off!!",
                "BROOO THATS MASSIVE 😭🔥 celebrate properly tonight!!",
                "YESSS 🙌🔥 tell me literally everything, how did it feel??",
            ]
            return random.choice(replies)

        if archetype == "playful" or intent == "banter":
            if rapport >= 0.5:
                replies = [
                    "nah you did NOT just say that with a straight face 💀👀",
                    "wait hold on let's unpack that chaos real quick 😭😏",
                    "okay main character energy, I see you 🙃👀",
                ]
            else:
                replies = [
                    "wait what are you even plotting right now 👀💀",
                    "lmaooo okay fair enough 😏",
                ]
            return random.choice(replies)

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
