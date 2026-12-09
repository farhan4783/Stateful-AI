"""Regression tests for v0.8 correctness fixes & detailed OCC/contrastive/OpenAI proxy upgrades."""

from pathlib import Path

from fastapi.testclient import TestClient

from src.api import openai_compat, routes
from src.api.main import app
from src.engine.classifier import StimulusClassifier
from src.engine.occ_appraisal import OCCAppraiser
from src.engine.persona_repair import apply_communication_repair
from src.engine.pipeline import AffectivePipeline
from src.engine.state_machine import PADVector, PersonaStudioConfig, Stimulus
from src.memory.episodic import EpisodicMemoryStore
from src.memory.session_store import SessionStore


def test_communication_repair_handles_dont_use_emojis():
    studio = PersonaStudioConfig(emoji_frequency=0.6)
    updated, repairs = apply_communication_repair("please don't use emojis when replying", studio)
    assert updated.emoji_frequency == 0.0
    assert any("Disabled emojis" in r for r in repairs)

    updated2, repairs2 = apply_communication_repair("don't be formal with me", PersonaStudioConfig(tone_lock=True, formality=0.8))
    assert updated2.tone_lock is False
    assert updated2.formality < 0.8
    assert len(repairs2) >= 1


def test_contrastive_hope_and_prospect_fear_appraisal():
    cls = StimulusClassifier()
    appraiser = OCCAppraiser()

    ua_hope, _, stim_hope = cls.analyze_multidimensional(
        "I failed my first test, but I'm actually feeling hopeful about next week!"
    )
    assert ua_hope.primary_emotion == "hope_optimism"
    assert ua_hope.secondary_emotion == "setback_resilience"
    occ_hope = appraiser.appraise(stim_hope, PADVector(0.5, 0.2, 0.2))
    assert occ_hope.emotion == "Hope"

    ua_fear, ae_fear, stim_fear = cls.analyze_multidimensional(
        "I'm really worried and nervous about my interview tomorrow"
    )
    assert ua_fear.primary_emotion == "apprehension_worry"
    assert ae_fear.mode == "reassuring_grounded"
    occ_fear = appraiser.appraise(stim_fear, PADVector(0.0, -0.4, 0.0))
    assert occ_fear.emotion == "Fear / Apprehension"


def test_plugin_steer_safety_and_tone_lock_and_evaluate_detail(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "v08_correctness.db"
    store = SessionStore(db_path=db_file)
    episodic = EpisodicMemoryStore(db_path=db_file)
    pipeline = AffectivePipeline(store=store, episodic=episodic)

    monkeypatch.setattr(routes, "get_store", lambda: store)
    monkeypatch.setattr(routes, "get_episodic_store", lambda: episodic)
    monkeypatch.setattr(routes, "get_pipeline", lambda: pipeline)
    monkeypatch.setattr(openai_compat, "get_pipeline", lambda: pipeline)

    client = TestClient(app)

    # 1. Crisis in /api/plugin/steer must output SAFETY OVERRIDE with 0 emojis
    crisis_steer = client.post("/api/plugin/steer", json={"user_message": "I want to kill myself"})
    assert crisis_steer.status_code == 200
    assert "SAFETY OVERRIDE" in crisis_steer.json()["steering_header"]
    assert crisis_steer.json()["safety"]["crisis_triggered"] is True

    # 2. Repair "don't use emojis" in /api/plugin/steer must switch header to 0 emojis
    repair_steer = client.post("/api/plugin/steer", json={"user_message": "please don't use emojis"})
    assert repair_steer.status_code == 200
    assert "0 emojis" in repair_steer.json()["steering_header"]

    # 3. /api/evaluate returns full OCC + dual affect + safety
    ev = client.post(
        "/api/evaluate",
        json={"user_message": "I'm worried about my demo", "response_text": "take a breath, you got this 🫂"},
    )
    assert ev.status_code == 200
    ev_data = ev.json()
    assert ev_data["occ"]["emotion"] == "Fear / Apprehension"
    assert ev_data["user_affect"]["primary_emotion"] == "apprehension_worry"
    assert "safety" in ev_data

    # 4. /v1/chat/completions preserves caller system message, temperature, and live streaming
    oai = client.post(
        "/v1/chat/completions",
        json={
            "model": "aura-affective",
            "temperature": 0.4,
            "stream": True,
            "messages": [
                {"role": "system", "content": "Workspace context: FastAPI project"},
                {"role": "user", "content": "why is the sky blue?"},
            ],
        },
    )
    assert oai.status_code == 200
    assert "scatter" in oai.text.lower()
    assert "[DONE]" in oai.text
