"""Tests for answer-giving intelligence, classifier word-boundary fixes, role normalization, and atomic persistence."""

from pathlib import Path

from fastapi.testclient import TestClient

from src.api import routes
from src.api.main import app
from src.engine.classifier import StimulusClassifier
from src.engine.pipeline import AffectivePipeline
from src.engine.sanitizer import OutputSanitizer
from src.engine.state_machine import AffectiveState, Stimulus
from src.llm.client import UnifiedLLMClient
from src.memory.episodic import EpisodicMemoryStore
from src.memory.session_store import SessionStore


def test_classifier_word_boundaries_prevent_false_positives():
    cls = StimulusClassifier()

    # "from" and "friend" contain "fr", should NOT trigger banter
    casual = cls.classify_heuristic("I got a letter from my friend today")
    assert casual.intent == "casual"

    # Venting + tech keyword should classify as venting, not serious
    stressed_dev = cls.classify_heuristic("ugh python is stressing me out today, I feel overwhelmed")
    assert stressed_dev.intent == "venting"

    # Casual question detection
    q = cls.classify_heuristic("why is the sky blue?")
    assert q.intent == "casual"
    assert q.is_casual is True
    assert q.reason == "Casual question"


def test_smart_responder_answers_math_science_advice_and_decisions(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "smart_ans.db"

    def _test_store() -> SessionStore:
        return SessionStore(db_path=db_file)

    def _test_episodic() -> EpisodicMemoryStore:
        return EpisodicMemoryStore(db_path=db_file)

    def _test_pipeline() -> AffectivePipeline:
        return AffectivePipeline(store=_test_store(), episodic=_test_episodic())

    monkeypatch.setattr(routes, "get_store", _test_store)
    monkeypatch.setattr(routes, "get_episodic_store", _test_episodic)
    monkeypatch.setattr(routes, "get_pipeline", _test_pipeline)

    client = TestClient(app)

    r_sky = client.post("/api/chat", json={"message": "why is the sky blue?", "provider": "demo"})
    assert r_sky.status_code == 200
    assert "scatter" in r_sky.json()["reply"].lower()

    r_math = client.post("/api/chat", json={"message": "what is 15% of 200?", "provider": "demo"})
    assert r_math.status_code == 200
    assert "30" in r_math.json()["reply"]

    r_expr = client.post("/api/chat", json={"message": "calculate 12 * 8 + 4", "provider": "demo"})
    assert r_expr.status_code == 200
    assert "100" in r_expr.json()["reply"]

    r_choice = client.post("/api/chat", json={"message": "should I take a nap or drink coffee?", "provider": "demo"})
    assert r_choice.status_code == 200
    assert "nap" in r_choice.json()["reply"].lower()


def test_role_alternation_and_plugin_steer_no_orphan_messages(tmp_path: Path, monkeypatch):
    merged = UnifiedLLMClient._normalize_alternation(
        [
            {"role": "assistant", "content": "leading assistant ignored"},
            {"role": "user", "content": "hello"},
            {"role": "user", "content": "second user"},
            {"role": "assistant", "content": "hi there"},
        ]
    )
    assert len(merged) == 2
    assert merged[0]["role"] == "user"
    assert "hello\nsecond user" == merged[0]["content"]
    assert merged[1]["role"] == "assistant"

    # Verify /api/plugin/steer does not pollute message history with user-only rows
    db_file = tmp_path / "plugin_clean.db"
    store = SessionStore(db_path=db_file)
    episodic = EpisodicMemoryStore(db_path=db_file)
    pipeline = AffectivePipeline(store=store, episodic=episodic)
    monkeypatch.setattr(routes, "get_store", lambda: store)
    monkeypatch.setattr(routes, "get_episodic_store", lambda: episodic)
    monkeypatch.setattr(routes, "get_pipeline", lambda: pipeline)

    client = TestClient(app)
    res = client.post("/api/plugin/steer", json={"user_message": "hey how's it going?"})
    assert res.status_code == 200
    sid = res.json()["session_id"]
    sess = client.get(f"/api/sessions/{sid}").json()
    assert sess["messages"] == []


def test_sanitizer_preserves_proper_nouns_when_softening_casing():
    san = OutputSanitizer()
    state = AffectiveState(archetype_key="chill")
    state.pad.arousal = -0.1
    stim = Stimulus(intent="casual", is_casual=True)

    out1 = san.sanitize("Alex should check that out 😌", state, stim)
    assert out1.startswith("Alex")

    out2 = san.sanitize("Honestly that makes total sense 😌", state, stim)
    assert out2.startswith("honestly")
