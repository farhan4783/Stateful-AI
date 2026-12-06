"""Tests for v0.5 industry upgrades: auth, rate limiting, metrics, idempotency, retries, structured bubbles, and ablation."""

import asyncio
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from src.api import routes
from src.api.main import app
from src.api.security import SlidingWindowRateLimiter
from src.engine.pipeline import AffectivePipeline
from src.engine.sanitizer import OutputSanitizer
from src.engine.state_machine import AffectiveState, Stimulus
from src.llm.client import LLMProviderError, UnifiedLLMClient
from src.memory.episodic import EpisodicMemoryStore
from src.memory.session_store import SessionStore
from sdk.python.aura_client import AsyncAuraClient, AuraClient


def test_structured_logical_bubbles_calibration():
    san = OutputSanitizer()
    state = AffectiveState(archetype_key="hyped")
    stim = Stimulus(intent="hype", is_casual=True)

    raw_json = '{"messages": ["BRO YOU DID IT!! ✨", "Three months of work paid off 😭🔥", "How are you celebrating?"]}'
    combined, bubbles = san.sanitize_logical_bubbles(raw_json, state, stim, double_text=True)
    assert len(bubbles) == 3
    assert "✨" not in combined
    assert "😭" in combined


def test_idempotency_key_and_session_version(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "idem.db"
    store = SessionStore(db_path=db_file)
    episodic = EpisodicMemoryStore(db_path=db_file)
    pipeline = AffectivePipeline(store=store, episodic=episodic)

    monkeypatch.setattr(routes, "get_store", lambda: store)
    monkeypatch.setattr(routes, "get_episodic_store", lambda: episodic)
    monkeypatch.setattr(routes, "get_pipeline", lambda: pipeline)

    client = TestClient(app)

    r1 = client.post(
        "/api/chat",
        json={"message": "hey what's up?", "idempotency_key": "req-abc-123"},
    )
    assert r1.status_code == 200
    assert "X-Request-ID" in r1.headers
    assert "X-Process-Time-Ms" in r1.headers
    sid = r1.json()["session_id"]

    # Duplicate retry with same idempotency key should NOT create a second turn
    r2 = client.post(
        "/api/chat",
        json={"message": "hey what's up?", "session_id": sid, "idempotency_key": "req-abc-123"},
    )
    assert r2.status_code == 200
    assert r2.json()["message_id"] == r1.json()["message_id"]

    sess = client.get(f"/api/sessions/{sid}").json()
    assert len(sess["messages"]) == 2  # exactly 1 user + 1 assistant
    assert sess["version"] >= 2


def test_security_api_key_and_rate_limiter(monkeypatch):
    limiter = SlidingWindowRateLimiter(rpm=2)
    ok1, rem1 = limiter.check("1.2.3.4")
    ok2, rem2 = limiter.check("1.2.3.4")
    ok3, rem3 = limiter.check("1.2.3.4")
    assert ok1 is True and rem1 == 1
    assert ok2 is True and rem2 == 0
    assert ok3 is False and rem3 == 0

    monkeypatch.setenv("AURA_API_KEY", "super-secret-token")
    client = TestClient(app)

    # /api/health remains public
    assert client.get("/api/health").status_code == 200

    # Protected routes reject missing/bad token
    unauth = client.get("/api/metrics")
    assert unauth.status_code == 401

    # Valid Bearer token succeeds
    auth = client.get("/api/metrics", headers={"Authorization": "Bearer super-secret-token"})
    assert auth.status_code == 200
    assert "total_requests" in auth.json()


def test_llm_retry_and_error_normalization():
    client = UnifiedLLMClient()
    attempts = {"n": 0}

    async def flaky_op():
        attempts["n"] += 1
        if attempts["n"] < 3:
            req = httpx.Request("POST", "https://example.com")
            resp = httpx.Response(503, request=req, text="Service Unavailable")
            raise httpx.HTTPStatusError("503", request=req, response=resp)
        return "recovered ok"

    res = asyncio.run(client._with_retry("gemini", flaky_op, max_attempts=3))
    assert res == "recovered ok"
    assert attempts["n"] == 3

    async def fatal_op():
        req = httpx.Request("POST", "https://example.com")
        resp = httpx.Response(401, request=req, text="Invalid API key")
        raise httpx.HTTPStatusError("401", request=req, response=resp)

    try:
        asyncio.run(client._with_retry("openai", fatal_op, max_attempts=3))
        assert False, "Expected LLMProviderError"
    except LLMProviderError as exc:
        assert exc.provider == "openai"
        assert exc.status_code == 401


def test_ablation_benchmark_endpoint_and_sdk_imports(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "ablation_api.db"
    store = SessionStore(db_path=db_file)
    episodic = EpisodicMemoryStore(db_path=db_file)
    pipeline = AffectivePipeline(store=store, episodic=episodic)

    monkeypatch.setattr(routes, "get_store", lambda: store)
    monkeypatch.setattr(routes, "get_episodic_store", lambda: episodic)
    monkeypatch.setattr(routes, "get_pipeline", lambda: pipeline)

    client = TestClient(app)
    res = client.post("/api/benchmark/ablation", json={"provider": "demo"})
    assert res.status_code == 200
    data = res.json()
    cfgs = data["configurations"]
    assert cfgs["4_full_aura_with_safety_memory_calibration"] > cfgs["1_base_unsteered"]
    assert data["lift_vs_baseline"]["full_aura"] > 0.25

    # Verify SDK classes instantiate cleanly
    sdk_sync = AuraClient("http://127.0.0.1:8000", api_key="k")
    sdk_async = AsyncAuraClient("http://127.0.0.1:8000", api_key="k")
    assert sdk_sync.headers["Authorization"] == "Bearer k"
    assert sdk_async.headers["Authorization"] == "Bearer k"
