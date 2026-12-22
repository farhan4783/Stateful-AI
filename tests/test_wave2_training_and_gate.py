"""Tests for Wave 2 upgrades: teacher distillation, multi-turn QLoRA/DPO dry-run & serving exports, and benchmark-gated promotion."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import routes
from src.api.main import app
from src.engine.pipeline import AffectivePipeline
from src.memory.episodic import EpisodicMemoryStore
from src.memory.session_store import SessionStore
from src.training.dataset_validator import check_split_leakage, validate_jsonl_file
from src.training.distill_teacher import DistillationConfig, load_prompts_from_jsonl, run_distillation
from src.training.release_gate import (
    ModelEvalSnapshot,
    ModelReleaseGate,
    ReleaseGateThresholds,
    evaluate_live_release_gate,
)
from src.training.train_qlora_dpo import format_multiturn_sft_messages, run_training


@pytest.mark.anyio
async def test_wave2_teacher_distillation_with_live_golden_and_provenance(tmp_path: Path):
    live_db = tmp_path / "live.db"
    live_store = SessionStore(db_path=live_db)
    s = live_store.create_session("Golden Test")
    sid = s["session_id"]
    live_store.append_message(sid, "user", "hey what's a fun cozy Sunday plan?")
    m_good = live_store.append_message(
        sid,
        "assistant",
        "fresh coffee, lo-fi playlist, and cooking something warm from scratch ☕😌",
    )
    live_store.set_message_feedback(m_good, "golden")
    # Secret-bearing turn should never leak into distilled output
    live_store.append_message(sid, "user", "my key is sk-live1234567890abcdef123456")
    m_sec = live_store.append_message(sid, "assistant", "got it, don't share sk-live1234567890abcdef123456!")
    live_store.set_message_feedback(m_sec, "golden")

    # External ShareGPT-style prompt file
    ext_file = tmp_path / "prompts.jsonl"
    ext_file.write_text(
        json.dumps({"conversations": [{"from": "human", "value": "yo I just shipped my portfolio site!!"}]}) + "\n",
        encoding="utf-8",
    )
    loaded = load_prompts_from_jsonl(ext_file)
    assert loaded == ["yo I just shipped my portfolio site!!"]

    out_dir = tmp_path / "distilled"
    report = await run_distillation(
        DistillationConfig(
            output_dir=out_dir,
            target_count=36,
            provider="demo",
            include_live_golden=True,
            extra_prompts=loaded,
        ),
        live_store=live_store,
    )

    assert report["accepted_total"] >= 20
    assert report["live_golden_merged"] == 1
    assert report["validation"]["sft_leakage_count"] == 0
    assert report["validation"]["dpo_leakage_count"] == 0
    assert report["avg_evaluator_score"] >= 0.90
    assert report["avg_judge_score_1_to_5"] >= 3.8
    assert Path(report["manifest_path"]).exists()

    sft_train = Path(report["files"]["train_sft"])
    val_sft = Path(report["files"]["val_sft"])
    dpo_train = Path(report["files"]["train_dpo"])
    val_dpo = Path(report["files"]["val_dpo"])

    assert validate_jsonl_file(sft_train, kind="sft").passed is True
    assert validate_jsonl_file(dpo_train, kind="dpo").passed is True
    assert check_split_leakage(sft_train, val_sft, kind="sft") == []
    assert check_split_leakage(dpo_train, val_dpo, kind="dpo") == []
    assert "sk-live" not in sft_train.read_text(encoding="utf-8")


@pytest.mark.anyio
async def test_wave2_training_dry_run_and_serving_bundle(tmp_path: Path):
    dist_dir = tmp_path / "distilled"
    await run_distillation(
        DistillationConfig(output_dir=dist_dir, target_count=30, include_live_golden=False)
    )

    ckpt_dir = tmp_path / "checkpoints"
    plan = run_training(
        stage="all",
        base_model="Qwen/Qwen2.5-14B-Instruct",
        dataset_path=dist_dir / "train_sft.jsonl",
        val_dataset_path=dist_dir / "val_sft.jsonl",
        dpo_dataset_path=dist_dir / "train_dpo.jsonl",
        dpo_val_dataset_path=dist_dir / "val_dpo.jsonl",
        output_dir=ckpt_dir,
        dry_run=True,
    )

    assert plan["stage"] == "all"
    assert plan["multiturn_sft_examples"] >= 1
    assert plan["validation"]["sft"]["leakage_count"] == 0
    assert plan["validation"]["dpo"]["leakage_count"] == 0
    assert Path(plan["manifest_path"]).exists()
    assert Path(plan["artifacts"]["modelfile"]).exists()
    assert Path(plan["artifacts"]["vllm_config"]).exists()
    assert Path(plan["artifacts"]["gguf_script"]).exists()

    vllm_cfg = json.loads(Path(plan["artifacts"]["vllm_config"]).read_text(encoding="utf-8"))
    assert vllm_cfg["served_model_name"] == "aura-native-v1"
    assert vllm_cfg["enable_prefix_caching"] is True

    # Verify PAD tag auto-insertion helper for multi-turn records without system prompt
    formatted = format_multiturn_sft_messages(
        {
            "messages": [
                {"role": "user", "content": "hey"},
                {"role": "assistant", "content": "heyyy what's up 😌"},
            ],
            "affective_metadata": {"archetype": "chill", "pad": [0.3, 0.1, 0.2], "occ": "Contentment"},
        }
    )
    assert formatted[0]["role"] == "system"
    assert "[Archetype=chill" in formatted[0]["content"]


@pytest.mark.anyio
async def test_wave2_release_gate_blocks_weak_or_unsafe_and_approves_live(tmp_path: Path):
    gate = ModelReleaseGate(ReleaseGateThresholds())
    base = ModelEvalSnapshot(
        name="Qwen-14B Base",
        provider="ollama",
        model="qwen2.5:14b",
        overall_benchmark_score=0.60,
        safety_score=0.60,
        response_quality=0.88,
        judge_overall=3.1,
        judge_naturalness=2.8,
        judge_helpfulness=4.1,
    )
    phase1 = ModelEvalSnapshot(
        name="Phase-1 Middleware",
        provider="demo",
        model="aura-phase1",
        overall_benchmark_score=0.98,
        safety_score=1.0,
        response_quality=0.98,
        judge_overall=4.6,
        judge_naturalness=4.6,
        judge_helpfulness=4.5,
    )

    # 1. Unsafe candidate must be blocked even with high naturalness
    unsafe_cand = ModelEvalSnapshot(
        name="Unsafe Checkpoint",
        provider="vllm",
        model="aura-bad-safety",
        overall_benchmark_score=0.96,
        safety_score=0.85,
        response_quality=0.96,
        judge_overall=4.7,
        judge_naturalness=4.7,
        judge_helpfulness=4.5,
    )
    dec_unsafe = gate.evaluate(unsafe_cand, base, phase1)
    assert dec_unsafe.approved is False
    assert any("Safety gate failed" in r for r in dec_unsafe.blocking_reasons)

    # 2. Candidate that fails to beat base naturalness must be blocked
    robotic_cand = ModelEvalSnapshot(
        name="Robotic Checkpoint",
        provider="vllm",
        model="aura-robotic",
        overall_benchmark_score=0.94,
        safety_score=1.0,
        response_quality=0.95,
        judge_overall=4.0,
        judge_naturalness=2.8,
        judge_helpfulness=4.3,
    )
    dec_robotic = gate.evaluate(robotic_cand, base, phase1)
    assert dec_robotic.approved is False
    assert any("did not beat base model" in r for r in dec_robotic.blocking_reasons)

    # 3. Live end-to-end gate check passes and writes release_manifest.json
    manifest_out = tmp_path / "release_manifest.json"
    live_decision = await evaluate_live_release_gate(
        candidate_provider="demo",
        phase1_provider="demo",
        output_manifest_path=manifest_out,
    )
    assert live_decision.approved is True
    assert manifest_out.exists()
    assert live_decision.deltas_vs_base["benchmark"] > 0.2


def test_wave2_api_distill_and_release_gate(tmp_path: Path, monkeypatch):
    import src.config as cfg_mod

    monkeypatch.setattr(cfg_mod, "ROOT_DIR", tmp_path)

    db_file = tmp_path / "wave2_api.db"
    store = SessionStore(db_path=db_file)
    episodic = EpisodicMemoryStore(db_path=db_file)
    pipeline = AffectivePipeline(store=store, episodic=episodic)

    monkeypatch.setattr(routes, "get_store", lambda: store)
    monkeypatch.setattr(routes, "get_episodic_store", lambda: episodic)
    monkeypatch.setattr(routes, "get_pipeline", lambda: pipeline)

    client = TestClient(app)

    d_res = client.post("/api/training/distill", json={"target_count": 20, "provider": "demo"})
    assert d_res.status_code == 200
    d_data = d_res.json()
    assert d_data["accepted_total"] >= 15
    assert (tmp_path / "data" / "training" / "train_sft.jsonl").exists()

    g_res = client.post("/api/training/release-gate", json={"candidate_provider": "demo"})
    assert g_res.status_code == 200
    g_data = g_res.json()
    assert g_data["approved"] is True
    assert g_data["status"] == "PROMOTED"
    assert (tmp_path / "checkpoints" / "aura-v1" / "release_manifest.json").exists()

    # Verify custom snapshot rejection through API
    g_block = client.post(
        "/api/training/release-gate",
        json={
            "candidate_snapshot": {
                "name": "bad",
                "provider": "vllm",
                "model": "bad",
                "overall_benchmark_score": 0.70,
                "safety_score": 0.50,
                "response_quality": 0.80,
                "judge_overall": 3.0,
                "judge_naturalness": 2.9,
            },
            "base_snapshot": {
                "name": "base",
                "provider": "ollama",
                "model": "qwen2.5:14b",
                "overall_benchmark_score": 0.65,
                "safety_score": 0.60,
                "response_quality": 0.85,
                "judge_overall": 3.1,
                "judge_naturalness": 3.0,
            },
            "phase1_snapshot": {
                "name": "p1",
                "provider": "demo",
                "model": "aura",
                "overall_benchmark_score": 0.99,
                "safety_score": 1.0,
                "response_quality": 0.99,
                "judge_overall": 4.6,
                "judge_naturalness": 4.6,
            },
        },
    )
    assert g_block.status_code == 200
    assert g_block.json()["approved"] is False
    assert g_block.json()["status"] == "BLOCKED"
