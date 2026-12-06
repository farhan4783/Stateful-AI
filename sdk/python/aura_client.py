"""Official Python SDK for Project AffectiveAI (Aura Middleware)."""

from __future__ import annotations

from typing import Any

import httpx


class AuraClient:
    """Synchronous Python SDK for Aura Middleware."""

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

    async def chat(self, message: str, **kwargs: Any) -> dict[str, Any]:
        payload = {"message": message, **{k: v for k, v in kwargs.items() if v is not None}}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{self.base_url}/api/chat", headers=self.headers, json=payload)
            resp.raise_for_status()
            return resp.json()
