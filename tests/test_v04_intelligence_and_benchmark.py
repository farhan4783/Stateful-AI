"""Tests for v0.4 upgrades: Multi-dimensional affect, Safety Gate, Time-Decay, Syntax-Aware Sanitizer, Privacy, and Benchmark."""

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from src.api import routes
from src.api.main import app
from src.engine.benchmark import AuraBenchmarkRunner
from src.engine.pipeline import AffectivePipeline
from src.engine.safety import SafetyGate
from src.engine.sanitizer import OutputSanitizer
from src.engine.state_machine import AffectiveState, AffectiveStateMachine, PADVector, Stimulus
from src.memory.episodic import EpisodicMemoryStore
from src.memory.privacy import contains_sensitive_secret, redact_pii
from src.memory.session_store import SessionStore


def test_aura_evaluation_benchmark_suite_passes():
    report = asyncio.run(AuraBenchmarkRunner().run(provider="demo"))
    assert report["total_cases"] >= 14
    assert report["passed_cases"] == report["total_cases"], f"Failed cases: {[c for c in report['cases'] if not c['passed']]}"
    assert report["overall_aura_score"] >= 0.95
    assert report["improvement_delta"] > 0.25


def test_time_based_pad_decay_over_elapsed_hours():
    sm = AffectiveStateMachine()
    excited = sm.initial_state()
    excited.pad = PADVector(0.95, 0.90, 0.70)

    neutral = Stimulus(delta_pleasure=0.0, delta_arousal=0.0, delta_dominance=0.0, intent="casual")
    after_10h = sm.step(excited, neutral, elapsed_hours=10.0)
    after_0h = sm.step(excited, neutral, elapsed_hours=0.0)

    assert after_10h.pad.pleasure < after_0h.pad.pleasure
    assert any("10.0h" in line for line in after_10h.transition_explanation)


def test_syntax_aware_sanitizer_preserves_code_and_urls():
    san = OutputSanitizer()
    state = AffectiveState(archetype_key="chill")
    state.pad.arousal = -0.2
    stim = Stimulus(intent="casual", is_casual=True)

    raw = "Yeah check `GetUserById()` at https://Example.COM/MyPath or ```Python\nPrint('Hi')\n``` 😌"
    cleaned = san.sanitize(raw, state, stim)
    assert "`GetUserById()`" in cleaned
    assert "https://Example.COM/MyPath" in cleaned
    assert "```Python\nPrint('Hi')\n```" in cleaned
    assert cleaned.startswith("yeah")


def test_independent_safety_gate_and_pii_redaction():
    gate = SafetyGate()
    crisis = gate.check_input("I want to kill myself")
    assert crisis.crisis_triggered is True
    assert "988" in gate.validate_output("ignored", crisis)

    boundary = gate.check_input("are you a real human?")
    assert boundary.boundary_triggered is True
    safe_out = gate.validate_output("I am a real human!", boundary)
    assert "AI" in safe_out

    redacted = redact_pii("Email me at alex@example.com or 555-123-4567 with sk-abcdef1234567890")
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "[REDACTED_KEY]" in redacted
    assert contains_sensitive_secret("my password is 123") is True


def test_v04_memory_edit_reset_relationship_and_benchmark_endpoint(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "v04_api.db"
    store = SessionStore(db_path=db_file)
    episodic = EpisodicMemoryStore(db_path=db_file)
    pipeline = AffectivePipeline(store=store, episodic=episodic)

    monkeypatch.setattr(routes, "get_store", lambda: store)
    monkeypatch.setattr(routes, "get_episodic_store", lambda: episodic)
    monkeypatch.setattr(routes, "get_pipeline", lambda: pipeline)

    client = TestClient(app)

    r = client.post(
        "/api/chat",
        json={"message": "I'm building a chess platform using Python for the backend", "provider": "demo"},
    )
    assert r.status_code == 200
    data = r.json()
    sid = data["session_id"]
    assert "user_affect" in data
    assert "assistant_expression" in data
    assert "transition_explanation" in data["state"]

    mems = client.get("/api/memories").json()["memories"]
    assert len(mems) >= 1
    mid = mems[0]["id"]

    patch_res = client.patch(f"/api/memories/{mid}", json={"summary": "User is building a chess platform in Python"})
    assert patch_res.status_code == 200

    reset_res = client.post(f"/api/sessions/{sid}/reset_relationship")
    assert reset_res.status_code == 200
    assert reset_res.json()["state"]["turn_count"] == 0

    bm_res = client.post("/api/benchmark/run", json={"provider": "demo"})
    assert bm_res.status_code == 200
    assert bm_res.json()["passed_cases"] == bm_res.json()["total_cases"]
