"""Integration tests for SessionStore, AffectivePipeline, and FastAPI routes."""

from pathlib import Path

from fastapi.testclient import TestClient

from src.api import routes
from src.api.main import app
from src.engine.pipeline import AffectivePipeline
from src.memory.session_store import SessionStore


def test_full_api_chat_flow_and_training_export(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "test_affective.db"

    def _test_store() -> SessionStore:
        return SessionStore(db_path=db_file)

    def _test_pipeline() -> AffectivePipeline:
        return AffectivePipeline(store=_test_store())

    monkeypatch.setattr(routes, "get_store", _test_store)
    monkeypatch.setattr(routes, "get_pipeline", _test_pipeline)

    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Static frontend & assets served cleanly
    index_res = client.get("/")
    assert index_res.status_code == 200
    assert "Aura" in index_res.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    # Turn 1: Hype message
    r1 = client.post("/api/chat", json={"message": "OMG I passed my exam!!", "provider": "demo"})
    assert r1.status_code == 200
    d1 = r1.json()
    sid = d1["session_id"]
    assert d1["stimulus"]["intent"] == "hype"
    assert d1["state"]["turn_count"] == 1
    assert d1["reply"]

    # Turn 2: Venting message in same session
    r2 = client.post(
        "/api/chat",
        json={"message": "actually now I am exhausted and stressed", "session_id": sid, "provider": "demo"},
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["state"]["turn_count"] == 2
    assert d2["state"]["archetype"] == "empathetic"

    # Export JSONL for Phase 2 SFT
    exp = client.get(f"/api/sessions/{sid}/export")
    assert exp.status_code == 200
    lines = [ln for ln in exp.text.strip().splitlines() if ln]
    assert len(lines) == 2

    # SSE streaming endpoint check
    stream_res = client.post("/api/chat/stream", json={"message": "yo!", "session_id": sid, "provider": "demo"})
    assert stream_res.status_code == 200
    assert "event: meta" in stream_res.text
    assert "event: done" in stream_res.text

    # Delete session
    del_res = client.delete(f"/api/sessions/{sid}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True
