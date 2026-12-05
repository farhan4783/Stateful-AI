"""Tests for v0.3 platform features: Evaluator, Double-Texting, OpenAI /v1 proxy, Compare, Analytics, and Synthetic Generator."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.api import openai_compat, routes
from src.api.main import app
from src.engine.evaluator import AffectiveEvaluator
from src.engine.pipeline import AffectivePipeline
from src.engine.sanitizer import OutputSanitizer
from src.engine.state_machine import AffectiveState, AffectiveStateMachine, Stimulus
from src.memory.episodic import EpisodicMemoryStore
from src.memory.session_store import SessionStore
from src.training.synthetic_generator import export_synthetic_datasets


def test_evaluator_scores_human_vs_robotic_replies():
    ev = AffectiveEvaluator()
    sm = AffectiveStateMachine()
    state = sm.initial_state()
    state.archetype_key = "hyped"
    stim = Stimulus(intent="hype", is_casual=True)

    good = ev.evaluate("WAIT NO WAY!! LETS GOOOO 🔥🥳", state, stim)
    bad = ev.evaluate("Certainly! As an AI, congrats! ✨🌟🎉🤖", state, stim)
    assert good.overall_score > 0.90
    assert bad.overall_score < 0.50
    assert bad.checks["no_robotic_filler"]["score"] == 0.0
    assert bad.checks["no_corporate_emojis"]["score"] == 0.0


def test_double_texting_splits_casual_hype_but_not_serious():
    sm = AffectiveStateMachine()
    state = sm.initial_state()
    state.archetype_key = "hyped"
    hype = Stimulus(intent="hype", is_casual=True)
    bubbles = OutputSanitizer.split_double_text(
        "WAIT NO WAY!! I knew you were gonna pull this off! 🔥🥳", state, hype
    )
    assert len(bubbles) >= 2

    serious = Stimulus(intent="serious", is_casual=False)
    serious_bubbles = OutputSanitizer.split_double_text(
        "First check the logs! Then restart the worker service carefully.", state, serious
    )
    assert len(serious_bubbles) == 1


def test_synthetic_dataset_bootstrap(tmp_path: Path):
    paths = export_synthetic_datasets(tmp_path / "train_out")
    assert paths["sft"].exists()
    assert paths["dpo"].exists()
    sft_lines = paths["sft"].read_text(encoding="utf-8").strip().splitlines()
    dpo_lines = paths["dpo"].read_text(encoding="utf-8").strip().splitlines()
    assert len(sft_lines) == len(dpo_lines) >= 5
    first_dpo = json.loads(dpo_lines[0])
    assert "prompt" in first_dpo and "chosen" in first_dpo and "rejected" in first_dpo


def test_v03_openai_compat_compare_analytics_and_global_export(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "v03_platform.db"

    def _test_store() -> SessionStore:
        return SessionStore(db_path=db_file)

    def _test_episodic() -> EpisodicMemoryStore:
        return EpisodicMemoryStore(db_path=db_file)

    def _test_pipeline() -> AffectivePipeline:
        return AffectivePipeline(store=_test_store(), episodic=_test_episodic())

    monkeypatch.setattr(routes, "get_store", _test_store)
    monkeypatch.setattr(routes, "get_episodic_store", _test_episodic)
    monkeypatch.setattr(routes, "get_pipeline", _test_pipeline)
    monkeypatch.setattr(openai_compat, "get_pipeline", _test_pipeline)

    client = TestClient(app)

    # 1. OpenAI-compatible /v1/models and /v1/chat/completions
    models_res = client.get("/v1/models")
    assert models_res.status_code == 200
    assert any(m["id"] == "aura-affective" for m in models_res.json()["data"])

    oai_res = client.post(
        "/v1/chat/completions",
        json={
            "model": "aura-hype-coach",
            "user": "user-42",
            "messages": [{"role": "user", "content": "BRO I JUST GOT PROMOTED!!"}],
        },
    )
    assert oai_res.status_code == 200
    oai_data = oai_res.json()
    assert oai_data["choices"][0]["message"]["content"]
    assert oai_data["aura_telemetry"]["evaluation"]["overall_score"] >= 0.8

    # OpenAI streaming
    oai_stream = client.post(
        "/v1/chat/completions",
        json={
            "model": "aura-affective",
            "user": "user-42",
            "stream": True,
            "messages": [{"role": "user", "content": "hey how's it going?"}],
        },
    )
    assert oai_stream.status_code == 200
    assert "chat.completion.chunk" in oai_stream.text
    assert "[DONE]" in oai_stream.text

    # 2. A/B Compare endpoint
    cmp_res = client.post(
        "/api/compare",
        json={"message": "BRO I PASSED MY EXAM!!", "provider": "demo"},
    )
    assert cmp_res.status_code == 200
    cmp_data = cmp_res.json()
    assert cmp_data["aura"]["evaluation"]["overall_score"] > cmp_data["baseline"]["evaluation"]["overall_score"]

    # 3. Evaluate endpoint
    eval_res = client.post(
        "/api/evaluate",
        json={"user_message": "yo what's up", "response_text": "chilling!! how's your day going? 😌"},
    )
    assert eval_res.status_code == 200
    assert eval_res.json()["evaluation"]["overall_score"] > 0.8

    # 4. Analytics & Global Export
    analytics_res = client.get("/api/analytics")
    assert analytics_res.status_code == 200
    stats = analytics_res.json()
    assert stats["total_sessions"] >= 1
    assert stats["total_assistant_turns"] >= 2

    export_all = client.get("/api/export/all?format=dpo")
    assert export_all.status_code == 200
    assert len(export_all.text.strip().splitlines()) >= 2
