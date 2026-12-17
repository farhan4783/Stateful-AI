"""Tests for v0.9 refinements: 26-scenario generator, dataset validator, leakage checks, Modelfile, and training API."""

from pathlib import Path

from fastapi.testclient import TestClient

from src.api import routes
from src.api.main import app
from src.engine.pipeline import AffectivePipeline
from src.memory.episodic import EpisodicMemoryStore
from src.memory.session_store import SessionStore
from src.training.dataset_validator import check_split_leakage, validate_jsonl_file, validate_jsonl_text
from src.training.synthetic_generator import SEED_SCENARIOS, export_synthetic_datasets
from src.training.train_qlora_dpo import write_ollama_modelfile


def test_expanded_synthetic_generator_and_validator(tmp_path: Path):
    out_dir = tmp_path / "train_v09"
    paths = export_synthetic_datasets(out_dir)

    assert len(SEED_SCENARIOS) >= 25
    for key in ["sft", "dpo", "train_sft", "val_sft", "train_dpo", "val_dpo"]:
        assert paths[key].exists()

    sft_train_rep = validate_jsonl_file(paths["train_sft"], kind="sft")
    dpo_train_rep = validate_jsonl_file(paths["train_dpo"], kind="dpo")
    assert sft_train_rep.passed is True
    assert dpo_train_rep.passed is True

    assert check_split_leakage(paths["train_sft"], paths["val_sft"], kind="sft") == []
    assert check_split_leakage(paths["train_dpo"], paths["val_dpo"], kind="dpo") == []


def test_dataset_validator_catches_pii_and_corporate_contamination():
    bad_sft = '{"messages":[{"role":"user","content":"email me at bob@test.com"},{"role":"assistant","content":"Certainly! As an AI, sure!"}]}\n'
    rep = validate_jsonl_text(bad_sft, kind="sft")
    assert rep.passed is False
    assert rep.pii_flagged_rows == 1
    assert rep.corporate_contaminated_rows == 1


def test_ollama_modelfile_generation(tmp_path: Path):
    mf = write_ollama_modelfile(tmp_path / "merged", base_gguf_or_tag="aura-v1.gguf")
    assert mf.exists()
    content = mf.read_text(encoding="utf-8")
    assert "FROM aura-v1.gguf" in content
    assert "Aura" in content


def test_training_readiness_and_bootstrap_api_and_call_me(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "v09_api.db"
    store = SessionStore(db_path=db_file)
    episodic = EpisodicMemoryStore(db_path=db_file)
    pipeline = AffectivePipeline(store=store, episodic=episodic)

    monkeypatch.setattr(routes, "get_store", lambda: store)
    monkeypatch.setattr(routes, "get_episodic_store", lambda: episodic)
    monkeypatch.setattr(routes, "get_pipeline", lambda: pipeline)

    client = TestClient(app)

    r_chat = client.post("/api/chat", json={"message": "hey, call me Jordan!"})
    assert r_chat.status_code == 200
    assert "Jordan" in r_chat.json()["reply"]

    ready_res = client.get("/api/training/readiness")
    assert ready_res.status_code == 200
    r_data = ready_res.json()
    assert r_data["seed_scenarios_available"] >= 25
    assert r_data["live_sft"]["passed"] is True
    assert r_data["live_dpo"]["passed"] is True
