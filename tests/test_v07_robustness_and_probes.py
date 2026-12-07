"""Tests for v0.7 robustness: circuit breaker, HTTP connection pool, /api/ready, search, security headers, and DB pruning."""

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from src.api import routes
from src.api.main import app
from src.engine.pipeline import AffectivePipeline
from src.llm.client import LLMProviderError, ProviderCircuitBreaker, UnifiedLLMClient
from src.memory.episodic import EpisodicMemoryStore
from src.memory.session_store import SessionStore


def test_circuit_breaker_opens_and_recovers():
    cb = ProviderCircuitBreaker(failure_threshold=2, cooldown_seconds=0.05)
    cb.ensure_closed("gemini")
    cb.record_failure("gemini")
    cb.ensure_closed("gemini")
    cb.record_failure("gemini")

    try:
        cb.ensure_closed("gemini")
        assert False, "Expected circuit breaker open"
    except LLMProviderError as exc:
        assert exc.status_code == 503

    import time

    time.sleep(0.06)
    cb.ensure_closed("gemini")


def test_shared_http_client_pooling():
    c1 = UnifiedLLMClient.get_http_client()
    c2 = UnifiedLLMClient.get_http_client()
    assert c1 is c2
    asyncio.run(UnifiedLLMClient.close_http_client())
    c3 = UnifiedLLMClient.get_http_client()
    assert c3 is not c1
    asyncio.run(UnifiedLLMClient.close_http_client())


def test_readiness_probe_security_headers_search_and_pruning(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "v07_robust.db"
    store = SessionStore(db_path=db_file)
    episodic = EpisodicMemoryStore(db_path=db_file)
    pipeline = AffectivePipeline(store=store, episodic=episodic)

    monkeypatch.setattr(routes, "get_store", lambda: store)
    monkeypatch.setattr(routes, "get_episodic_store", lambda: episodic)
    monkeypatch.setattr(routes, "get_pipeline", lambda: pipeline)

    with TestClient(app) as client:
        ready = client.get("/api/ready")
        assert ready.status_code == 200
        assert ready.json()["status"] == "ready"
        assert ready.headers.get("X-Content-Type-Options") == "nosniff"
        assert ready.headers.get("X-Frame-Options") == "SAMEORIGIN"

        client.post("/api/sessions", json={"title": "Alpha Startup Chat"})
        client.post("/api/sessions", json={"title": "Beta Coding Help"})
        filtered = client.get("/api/sessions?q=Alpha").json()["sessions"]
        assert len(filtered) == 1
        assert filtered[0]["title"] == "Alpha Startup Chat"

    # Verify stale idempotency & expired memory pruning
    past = (datetime.now(timezone.utc) - timedelta(hours=48)).isoformat()
    with store._connect() as conn:
        conn.execute(
            "INSERT INTO idempotency_cache (idem_key, response_json, created_at) VALUES (?, ?, ?)",
            ("stale-key", "{}", past),
        )
    assert store.cleanup_expired(max_idempotency_hours=24) == 1

    with episodic._connect() as conn:
        conn.execute(
            "INSERT INTO episodic_memories (session_id, category, summary, confidence, emotional_weight, expires_at, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("s1", "milestone", "Expired test event", 0.8, 0.8, past, past),
        )
    assert episodic.purge_expired() == 1
