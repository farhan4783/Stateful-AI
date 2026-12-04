"""Tests for OCC appraisal, episodic memory recall, DPO export, presets, and plugin API."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.api import routes
from src.api.main import app
from src.engine.occ_appraisal import OCCAppraiser
from src.engine.pipeline import AffectivePipeline
from src.engine.state_machine import PADVector, Stimulus
from src.memory.episodic import EpisodicMemoryStore
from src.memory.session_store import SessionStore


def test_occ_appraisal_maps_intents_and_relief():
    appraiser = OCCAppraiser()
    hype = appraiser.appraise(
        Stimulus(intent="hype", delta_pleasure=0.8),
        PADVector(0.8, 0.8, 0.5),
    )
    assert "Joy" in hype.emotion
    assert hype.desirability > 0.5

    hostile = appraiser.appraise(
        Stimulus(intent="hostile", delta_pleasure=-0.8),
        PADVector(-0.5, 0.3, 0.4),
    )
    assert "Irritation" in hostile.emotion or "Reproach" in hostile.emotion

    relief = appraiser.appraise(
        Stimulus(intent="casual"),
        PADVector(0.2, 0.0, 0.1),
        previous_pad=PADVector(-0.3, 0.2, 0.0),
    )
    assert relief.emotion == "Relief"


def test_episodic_memory_cross_session_extraction_and_recall(tmp_path: Path):
    db_file = tmp_path / "episodic_test.db"
    mem = EpisodicMemoryStore(db_path=db_file)

    stored = mem.extract_and_store("hey my name is Alex and I'm working on an emotional AI app", "s1", "casual")
    assert len(stored) >= 1

    recalled = mem.recall("what is my name and what am I working on?")
    assert any("Alex" in item for item in recalled)

    all_mems = mem.list_memories()
    assert len(all_mems) >= 1
    assert mem.delete_memory(all_mems[0]["id"]) is True


def test_upgraded_api_presets_feedback_dpo_trajectory_and_plugin(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "upgraded_api.db"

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

    presets_res = client.get("/api/presets")
    assert presets_res.status_code == 200
    assert "hype_coach" in presets_res.json()["presets"]

    # Chat with memory extraction + preset
    r1 = client.post(
        "/api/chat",
        json={
            "message": "hey my name is Priya and I passed my final exam!!",
            "provider": "demo",
            "preset": "hype_coach",
            "emoji_intensity": "expressive",
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    sid = d1["session_id"]
    msg_id = d1["message_id"]
    assert d1["occ"]["emotion"]
    assert len(d1["new_memories"]) >= 1

    # Mark golden feedback
    fb = client.post(f"/api/messages/{msg_id}/feedback", json={"feedback": "golden"})
    assert fb.status_code == 200
    assert fb.json()["feedback"] == "golden"

    # Trajectory check
    traj = client.get(f"/api/sessions/{sid}/trajectory")
    assert traj.status_code == 200
    assert len(traj.json()["points"]) == 1

    # DPO export check
    dpo = client.get(f"/api/sessions/{sid}/export?format=dpo")
    assert dpo.status_code == 200
    row = json.loads(dpo.text.strip().splitlines()[0])
    assert "prompt" in row and "chosen" in row and "rejected" in row
    assert row["affective_metadata"]["feedback"] == "golden"

    # Memories endpoint check
    mems = client.get("/api/memories")
    assert mems.status_code == 200
    assert len(mems.json()["memories"]) >= 1

    # Browser Plugin endpoints
    steer = client.post("/api/plugin/steer", json={"user_message": "bro no way 💀", "session_id": sid})
    assert steer.status_code == 200
    assert "[Aura Affective Tone:" in steer.json()["steered_prompt"]

    san = client.post(
        "/api/plugin/sanitize",
        json={
            "raw_response": "Certainly! As an AI, that is wild ✨🌟👀",
            "user_message": "bro no way 💀",
            "session_id": sid,
        },
    )
    assert san.status_code == 200
    assert "Certainly!" not in san.json()["sanitized_response"]
    assert "✨" not in san.json()["sanitized_response"]
