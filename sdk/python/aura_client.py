"""Official Python SDK for Project AffectiveAI (Aura Middleware) — PyPI package `aura-affective`."""

from __future__ import annotations

from typing import Any

import httpx


class AuraClient:
    """Synchronous Python SDK for Aura Middleware (Chat, Voice, Auth, Privacy, Eval & Memory)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        api_key: str | None = None,
        timeout: float = 45.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.timeout = timeout

    def set_token(self, token: str) -> None:
        self.headers["Authorization"] = f"Bearer {token}"

    def register(self, username: str, password: str, training_consent: bool = False) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/api/auth/register",
                headers=self.headers,
                json={"username": username, "password": password, "training_consent": training_consent},
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("access_token"):
                self.set_token(data["access_token"])
            return data

    def login(self, username: str, password: str) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/api/auth/login",
                headers=self.headers,
                json={"username": username, "password": password},
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("access_token"):
                self.set_token(data["access_token"])
            return data

    def chat(
        self,
        message: str,
        session_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        preset: str = "balanced",
        double_text: bool = False,
        idempotency_key: str | None = None,
        studio_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "message": message,
            "session_id": session_id,
            "provider": provider,
            "model": model,
            "preset": preset,
            "double_text": double_text,
            "idempotency_key": idempotency_key,
            "studio_override": studio_override,
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/api/chat",
                headers=self.headers,
                json={k: v for k, v in payload.items() if v is not None},
            )
            resp.raise_for_status()
            return resp.json()

    def compare(self, message: str, preset: str = "balanced") -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/api/compare",
                headers=self.headers,
                json={"message": message, "preset": preset},
            )
            resp.raise_for_status()
            return resp.json()

    def judge(self, user_message: str, response_text: str) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/api/judge",
                headers=self.headers,
                json={"user_message": user_message, "response_text": response_text},
            )
            resp.raise_for_status()
            return resp.json()

    def voice_turn(
        self,
        message: str | None = None,
        audio_b64: str | None = None,
        session_id: str | None = None,
        tts_provider: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "message": message,
            "audio_b64": audio_b64,
            "session_id": session_id,
            "tts_provider": tts_provider,
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/api/voice/turn",
                headers=self.headers,
                json={k: v for k, v in payload.items() if v is not None},
            )
            resp.raise_for_status()
            return resp.json()

    def run_ablation_benchmark(self, provider: str = "demo") -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/api/benchmark/ablation",
                headers=self.headers,
                json={"provider": provider},
            )
            resp.raise_for_status()
            return resp.json()

    def list_memories(self) -> list[dict[str, Any]]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(f"{self.base_url}/api/memories", headers=self.headers)
            resp.raise_for_status()
            return resp.json().get("memories", [])

    def privacy_export(self) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(f"{self.base_url}/api/privacy/export", headers=self.headers)
            resp.raise_for_status()
            return resp.json()

    def privacy_delete_all(self, delete_account: bool = False) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.delete(
                f"{self.base_url}/api/privacy/user-data",
                headers=self.headers,
                params={"delete_account": delete_account},
            )
            resp.raise_for_status()
            return resp.json()

    def metrics(self) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(f"{self.base_url}/api/metrics", headers=self.headers)
            resp.raise_for_status()
            return resp.json()


class AsyncAuraClient:
    """Asynchronous Python SDK for Aura Middleware."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        api_key: str | None = None,
        timeout: float = 45.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.timeout = timeout

    def set_token(self, token: str) -> None:
        self.headers["Authorization"] = f"Bearer {token}"

    async def chat(self, message: str, **kwargs: Any) -> dict[str, Any]:
        payload = {"message": message, **{k: v for k, v in kwargs.items() if v is not None}}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{self.base_url}/api/chat", headers=self.headers, json=payload)
            resp.raise_for_status()
            return resp.json()

    async def voice_turn(self, message: str | None = None, **kwargs: Any) -> dict[str, Any]:
        payload = {k: v for k, v in {"message": message, **kwargs}.items() if v is not None}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{self.base_url}/api/voice/turn", headers=self.headers, json=payload)
            resp.raise_for_status()
            return resp.json()

    async def metrics(self) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(f"{self.base_url}/api/metrics", headers=self.headers)
            resp.raise_for_status()
            return resp.json()
