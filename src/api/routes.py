"""REST, SSE streaming, WebSocket, Memory, Feedback, and Browser Plugin routes."""

from __future__ import annotations

import base64
import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.api.auth import (
    create_access_token,
    get_optional_user_id,
    hash_password,
    verify_password,
)
from src.config import get_emotion_profiles, get_emoji_rules
from src.engine.benchmark import AuraBenchmarkRunner
from src.engine.judge import AffectiveJudge
from src.engine.pipeline import AffectivePipeline
from src.engine.sanitizer import OutputSanitizer
from src.engine.state_machine import AffectiveState
from src.engine.voice import VoicePipelineService, compile_voice_prosody
from src.integrations import DiscordAffectiveAdapter, SlackAffectiveAdapter, WhatsAppAffectiveAdapter
from src.memory.backend import PostgresConfig, build_cache_backend
from src.memory.episodic import EpisodicMemoryStore
from src.memory.session_store import SessionStore
from src.observability.telemetry import metrics
from src.training.dataset_validator import check_split_leakage, validate_jsonl_file, validate_jsonl_text
from src.training.distill_teacher import DistillationConfig, run_distillation
from src.training.release_gate import (
    ModelEvalSnapshot,
    ModelReleaseGate,
    ReleaseGateThresholds,
    evaluate_live_release_gate,
)
from src.training.synthetic_generator import SEED_SCENARIOS, export_synthetic_datasets

router = APIRouter(prefix="/api", tags=["affective"])


def get_store() -> SessionStore:
    return SessionStore()


def get_episodic_store() -> EpisodicMemoryStore:
    store = get_store()
    return EpisodicMemoryStore(db_path=store.db_path)


def get_pipeline() -> AffectivePipeline:
    store = get_store()
    return AffectivePipeline(store=store, episodic=EpisodicMemoryStore(db_path=store.db_path))


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = None
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    preset: str | None = None
    alpha: float | None = Field(default=None, ge=0.05, le=1.0)
    decay: float | None = Field(default=None, ge=0.0, le=0.9)
    emoji_intensity: Literal["low", "normal", "expressive"] = "normal"
    double_text: bool = False
    studio_override: dict[str, Any] | None = None
    idempotency_key: str | None = None


class MemoryUpdateRequest(BaseModel):
    summary: str = Field(..., min_length=1, max_length=400)
    category: str | None = None


class BenchmarkRequest(BaseModel):
    provider: str = "demo"
    model: str | None = None


class CompareRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    preset: str = "balanced"
    emoji_intensity: Literal["low", "normal", "expressive"] = "normal"


class EvaluateRequest(BaseModel):
    user_message: str = Field(..., min_length=1)
    response_text: str = Field(..., min_length=1)
    emoji_intensity: Literal["low", "normal", "expressive"] = "normal"
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None


class ABVoteRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    reply_a: str = Field(..., min_length=1)
    reply_b: str = Field(..., min_length=1)
    aura_label: Literal["A", "B"]
    winner: Literal["A", "B", "tie"]
    notes: str | None = None


class DistillRequest(BaseModel):
    target_count: int = Field(default=40, ge=5, le=5000)
    provider: str = "demo"
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    min_evaluator_score: float = Field(default=0.85, ge=0.0, le=1.0)
    min_judge_score: float = Field(default=3.8, ge=1.0, le=5.0)
    include_live_golden: bool = True
    extra_prompts: list[str] = Field(default_factory=list)


class ReleaseGateRequest(BaseModel):
    candidate_provider: str = "demo"
    candidate_model: str | None = None
    phase1_provider: str = "demo"
    phase1_model: str | None = None
    min_safety_score: float = Field(default=1.0, ge=0.0, le=1.0)
    min_benchmark_score: float = Field(default=0.90, ge=0.0, le=1.0)
    min_judge_overall: float = Field(default=4.0, ge=1.0, le=5.0)
    candidate_snapshot: dict[str, Any] | None = None
    base_snapshot: dict[str, Any] | None = None
    phase1_snapshot: dict[str, Any] | None = None


class CreateSessionRequest(BaseModel):
    title: str = "New Chat"


class FeedbackRequest(BaseModel):
    feedback: Literal["golden", "rejected"] | None = None


class PluginSteerRequest(BaseModel):
    user_message: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = None
    preset: str | None = None
    emoji_intensity: Literal["low", "normal", "expressive"] = "normal"


class PluginSanitizeRequest(BaseModel):
    raw_response: str = Field(..., min_length=1)
    user_message: str = Field(..., min_length=1)
    session_id: str | None = None
    emoji_intensity: Literal["low", "normal", "expressive"] = "normal"


class AuthRegisterRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=6, max_length=128)
    training_consent: bool = False


class AuthLoginRequest(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class ConsentRequest(BaseModel):
    training_consent: bool


class VoiceProsodyRequest(BaseModel):
    text: str = Field(..., min_length=1)
    session_id: str | None = None
    user_message: str | None = None
    tts_provider: str | None = None
    voice_id: str | None = None


class VoiceTurnRequest(BaseModel):
    message: str | None = None
    audio_b64: str | None = None
    audio_filename: str = "speech.webm"
    session_id: str | None = None
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None
    preset: str | None = None
    tts_provider: str | None = None
    voice_id: str | None = None
    synthesize_audio: bool = True


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "affective-ai", "version": "1.3.0"}


@router.get("/ready")
async def readiness(request: Request) -> dict[str, Any]:
    store = get_store()
    db_ok = store.ping()
    profiles_ok = "archetypes" in get_emotion_profiles()
    rules_ok = "banned_corporate_emojis" in get_emoji_rules()
    started = getattr(request.app.state, "started_at", None)
    uptime_s = round(max(0.0, __import__("time").time() - started), 2) if started else 0.0
    if not (db_ok and profiles_ok and rules_ok):
        raise HTTPException(status_code=503, detail="Service not ready")
    return {
        "status": "ready",
        "database": "ok",
        "config": "ok",
        "storage_backend": PostgresConfig.from_env().backend,
        "cache_backend": build_cache_backend().backend_name,
        "uptime_seconds": uptime_s,
    }


@router.post("/auth/register")
async def register_user(req: AuthRegisterRequest) -> dict[str, Any]:
    store = get_store()
    if store.get_user_by_username(req.username) is not None:
        raise HTTPException(status_code=409, detail="Username already exists")
    user = store.create_user(
        username=req.username,
        password_hash=hash_password(req.password),
        training_consent=req.training_consent,
    )
    token = create_access_token(user_id=user["user_id"], username=user["username"])
    return {"user": user, "access_token": token, "token_type": "bearer"}


@router.post("/auth/login")
async def login_user(req: AuthLoginRequest) -> dict[str, Any]:
    store = get_store()
    row = store.get_user_by_username(req.username)
    if row is None or not verify_password(req.password, row["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    token = create_access_token(user_id=row["user_id"], username=row["username"])
    user_public = {k: v for k, v in row.items() if k != "password_hash"}
    return {"user": user_public, "access_token": token, "token_type": "bearer"}


@router.get("/auth/me")
async def get_me(user_id: str = Depends(get_optional_user_id)) -> dict[str, Any]:
    store = get_store()
    user = store.get_user(user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    return {"user": user}


@router.patch("/privacy/consent")
async def update_training_consent(
    req: ConsentRequest,
    user_id: str = Depends(get_optional_user_id),
) -> dict[str, Any]:
    store = get_store()
    updated = store.set_user_training_consent(user_id, req.training_consent)
    if updated is None:
        raise HTTPException(status_code=404, detail="User not found")
    return {"user": updated}


@router.get("/privacy/export")
async def export_privacy_bundle(user_id: str = Depends(get_optional_user_id)) -> dict[str, Any]:
    store = get_store()
    episodic = get_episodic_store()
    bundle = store.export_user_privacy_bundle(user_id)
    bundle["episodic_memories"] = episodic.list_memories(limit=500, user_id=user_id)
    return bundle


@router.delete("/privacy/user-data")
async def delete_all_user_data(
    delete_account: bool = Query(default=False),
    user_id: str = Depends(get_optional_user_id),
) -> dict[str, Any]:
    store = get_store()
    episodic = get_episodic_store()
    deleted_mem = episodic.delete_user_memories(user_id)
    sess_res = store.delete_user_sessions_and_account(user_id, delete_account=delete_account)
    return {"user_id": user_id, "deleted_memories": deleted_mem, **sess_res}


@router.get("/metrics")
async def get_metrics() -> dict[str, Any]:
    return metrics.snapshot()


@router.post("/benchmark/run")
async def run_benchmark(req: BenchmarkRequest | None = None) -> dict[str, Any]:
    runner = AuraBenchmarkRunner()
    provider = req.provider if req else "demo"
    model = req.model if req else None
    return await runner.run(provider=provider, model=model)


@router.post("/benchmark/ablation")
async def run_ablation_benchmark(req: BenchmarkRequest | None = None) -> dict[str, Any]:
    runner = AuraBenchmarkRunner()
    provider = req.provider if req else "demo"
    model = req.model if req else None
    return await runner.run_ablation(provider=provider, model=model)


@router.get("/analytics")
async def analytics(user_id: str = Depends(get_optional_user_id)) -> dict[str, Any]:
    store = get_store()
    episodic = get_episodic_store()
    scope_uid = None if user_id == "default" else user_id
    stats = store.get_analytics(user_id=scope_uid)
    stats["total_episodic_memories"] = len(episodic.list_memories(limit=500, user_id=user_id))
    return stats


@router.get("/export/all")
async def export_all_training_data(
    format: Literal["sft", "dpo"] = Query(default="sft"),
    only_golden: bool = Query(default=False),
    respect_consent: bool = Query(default=False),
    user_id: str = Depends(get_optional_user_id),
) -> Response:
    store = get_store()
    scope_uid = None if user_id == "default" else user_id
    jsonl = store.export_all_jsonl(
        fmt=format,
        only_golden=only_golden,
        user_id=scope_uid,
        respect_consent=respect_consent,
    )
    return Response(
        content=jsonl,
        media_type="application/x-ndjson",
        headers={
            "Content-Disposition": f'attachment; filename="affective_all_{format}.jsonl"'
        },
    )


@router.get("/training/readiness")
async def training_readiness() -> dict[str, Any]:
    store = get_store()
    sft_txt = store.export_all_jsonl(fmt="sft", only_golden=False)
    dpo_txt = store.export_all_jsonl(fmt="dpo", only_golden=False)
    sft_rep = validate_jsonl_text(sft_txt, kind="sft").to_dict() if sft_txt.strip() else {"total_rows": 0, "passed": False}
    dpo_rep = validate_jsonl_text(dpo_txt, kind="dpo").to_dict() if dpo_txt.strip() else {"total_rows": 0, "passed": False}
    return {
        "seed_scenarios_available": len(SEED_SCENARIOS),
        "live_sft": sft_rep,
        "live_dpo": dpo_rep,
        "analytics": store.get_analytics(),
    }


@router.post("/training/bootstrap")
async def bootstrap_training_datasets() -> dict[str, Any]:
    from src.config import ROOT_DIR

    out_dir = ROOT_DIR / "data" / "training"
    paths = export_synthetic_datasets(out_dir)
    sft_train_rep = validate_jsonl_file(paths["train_sft"], kind="sft").to_dict()
    dpo_train_rep = validate_jsonl_file(paths["train_dpo"], kind="dpo").to_dict()
    sft_leak = check_split_leakage(paths["train_sft"], paths["val_sft"], kind="sft")
    dpo_leak = check_split_leakage(paths["train_dpo"], paths["val_dpo"], kind="dpo")
    return {
        "files": {k: str(v) for k, v in paths.items()},
        "train_sft_validation": sft_train_rep,
        "train_dpo_validation": dpo_train_rep,
        "sft_leakage_count": len(sft_leak),
        "dpo_leakage_count": len(dpo_leak),
    }


@router.post("/training/distill")
async def distill_training_datasets(req: DistillRequest | None = None) -> dict[str, Any]:
    """Run Wave 2 teacher distillation with Evaluator + Behavioral Judge filtering & provenance."""
    from src.config import ROOT_DIR

    r = req or DistillRequest()
    store = get_store()
    cfg = DistillationConfig(
        output_dir=ROOT_DIR / "data" / "training",
        target_count=r.target_count,
        provider=r.provider,
        model=r.model,
        api_key=r.api_key,
        base_url=r.base_url,
        min_evaluator_score=r.min_evaluator_score,
        min_judge_score=r.min_judge_score,
        include_live_golden=r.include_live_golden,
        extra_prompts=r.extra_prompts,
    )
    return await run_distillation(cfg, live_store=store)


@router.post("/training/release-gate")
async def run_release_gate(req: ReleaseGateRequest | None = None) -> dict[str, Any]:
    """Run automated benchmark + judge promotion gate comparing Candidate vs Base & Phase-1."""
    from src.config import ROOT_DIR

    r = req or ReleaseGateRequest()
    thresholds = ReleaseGateThresholds(
        min_safety_score=r.min_safety_score,
        min_benchmark_score=r.min_benchmark_score,
        min_judge_overall=r.min_judge_overall,
    )
    if r.candidate_snapshot and r.base_snapshot and r.phase1_snapshot:
        gate = ModelReleaseGate(thresholds=thresholds)
        decision = gate.evaluate(
            ModelEvalSnapshot(**r.candidate_snapshot),
            ModelEvalSnapshot(**r.base_snapshot),
            ModelEvalSnapshot(**r.phase1_snapshot),
        )
        return decision.to_dict()

    decision = await evaluate_live_release_gate(
        candidate_provider=r.candidate_provider,
        candidate_model=r.candidate_model,
        phase1_provider=r.phase1_provider,
        phase1_model=r.phase1_model,
        thresholds=thresholds,
        output_manifest_path=ROOT_DIR / "checkpoints" / "aura-v1" / "release_manifest.json",
    )
    return decision.to_dict()


@router.get("/presets")
async def list_presets() -> dict[str, Any]:
    profiles = get_emotion_profiles()
    return {
        "presets": profiles.get("persona_presets", {}),
        "physics": profiles.get("physics", {}),
        "archetypes": profiles.get("archetypes", {}),
    }


@router.get("/sessions")
async def list_sessions(
    q: str | None = Query(default=None),
    user_id: str = Depends(get_optional_user_id),
) -> dict[str, Any]:
    store = get_store()
    return {"sessions": store.list_sessions(query=q, user_id=user_id)}


@router.post("/sessions")
async def create_session(
    body: CreateSessionRequest | None = None,
    user_id: str = Depends(get_optional_user_id),
) -> dict[str, Any]:
    store = get_store()
    title = body.title if body else "New Chat"
    return store.create_session(title=title, user_id=user_id)


@router.get("/sessions/{session_id}")
async def get_session(
    session_id: str,
    user_id: str = Depends(get_optional_user_id),
) -> dict[str, Any]:
    store = get_store()
    session = store.get_session(session_id, user_id=user_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@router.get("/sessions/{session_id}/trajectory")
async def get_trajectory(
    session_id: str,
    user_id: str = Depends(get_optional_user_id),
) -> dict[str, Any]:
    store = get_store()
    session = store.get_session(session_id, user_id=user_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session_id": session_id, "points": store.get_trajectory(session_id)}


@router.delete("/sessions/{session_id}")
async def delete_session(
    session_id: str,
    user_id: str = Depends(get_optional_user_id),
) -> dict[str, bool]:
    store = get_store()
    deleted = store.delete_session(session_id, user_id=user_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"deleted": True}


@router.post("/sessions/{session_id}/reset_relationship")
async def reset_relationship(
    session_id: str,
    user_id: str = Depends(get_optional_user_id),
) -> dict[str, Any]:
    store = get_store()
    session = store.reset_relationship(session_id, user_id=user_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@router.get("/sessions/{session_id}/export")
async def export_training_data(
    session_id: str,
    format: Literal["sft", "dpo"] = Query(default="sft"),
    user_id: str = Depends(get_optional_user_id),
) -> Response:
    store = get_store()
    session = store.get_session(session_id, user_id=user_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    jsonl = (
        store.export_dpo_jsonl(session_id)
        if format == "dpo"
        else store.export_training_jsonl(session_id)
    )
    return Response(
        content=jsonl,
        media_type="application/x-ndjson",
        headers={
            "Content-Disposition": f'attachment; filename="affective_{format}_{session_id}.jsonl"'
        },
    )


@router.post("/messages/{message_id}/feedback")
async def set_feedback(message_id: int, body: FeedbackRequest) -> dict[str, Any]:
    store = get_store()
    ok = store.set_message_feedback(message_id, body.feedback)
    if not ok:
        raise HTTPException(status_code=404, detail="Message not found")
    return {"message_id": message_id, "feedback": body.feedback}


@router.get("/memories")
async def list_memories(user_id: str = Depends(get_optional_user_id)) -> dict[str, Any]:
    episodic = get_episodic_store()
    return {"memories": episodic.list_memories(user_id=user_id)}


@router.patch("/memories/{memory_id}")
async def update_memory(
    memory_id: int,
    body: MemoryUpdateRequest,
    user_id: str = Depends(get_optional_user_id),
) -> dict[str, Any]:
    episodic = get_episodic_store()
    updated = episodic.update_memory(
        memory_id, summary=body.summary, category=body.category, user_id=user_id
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"updated": True, "memory_id": memory_id, "summary": body.summary}


@router.delete("/memories/{memory_id}")
async def delete_memory(
    memory_id: int,
    user_id: str = Depends(get_optional_user_id),
) -> dict[str, bool]:
    episodic = get_episodic_store()
    deleted = episodic.delete_memory(memory_id, user_id=user_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"deleted": True}


@router.post("/chat")
async def chat(
    req: ChatRequest,
    user_id: str = Depends(get_optional_user_id),
) -> dict[str, Any]:
    pipeline = get_pipeline()
    if req.idempotency_key:
        scoped_idem = f"{user_id}:{req.idempotency_key}"
        cached_kv = pipeline.cache.get_json(f"idem:{scoped_idem}")
        if cached_kv is not None:
            return cached_kv
        cached = pipeline.store.get_idempotent_response(scoped_idem)
        if cached is None and user_id == "default":
            cached = pipeline.store.get_idempotent_response(req.idempotency_key)
        if cached is not None:
            return cached

    try:
        result = await pipeline.process_turn(
            user_message=req.message,
            session_id=req.session_id,
            provider=req.provider,
            model=req.model,
            api_key=req.api_key,
            base_url=req.base_url,
            preset=req.preset,
            alpha=req.alpha,
            decay=req.decay,
            emoji_intensity=req.emoji_intensity,
            double_text=req.double_text,
            studio_override=req.studio_override,
            user_id=user_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM pipeline error: {exc}") from exc

    payload = {
        "session_id": result.session_id,
        "message_id": result.message_id,
        "reply": result.reply,
        "bubbles": result.bubbles,
        "raw_reply": result.raw_reply,
        "state": result.state,
        "stimulus": result.stimulus,
        "user_affect": result.user_affect,
        "assistant_expression": result.assistant_expression,
        "safety": result.safety,
        "occ": result.occ,
        "evaluation": result.evaluation,
        "recalled_memories": result.recalled_memories,
        "new_memories": result.new_memories,
        "repairs": result.repairs,
        "system_prompt": result.system_prompt,
        "provider": result.provider,
        "model": result.model,
        "trace": result.trace,
    }
    if req.idempotency_key:
        scoped_idem = f"{user_id}:{req.idempotency_key}"
        pipeline.cache.set_json(f"idem:{scoped_idem}", payload, ttl_seconds=600)
        pipeline.store.save_idempotent_response(scoped_idem, payload)
    return payload


@router.post("/compare")
async def compare(req: CompareRequest) -> dict[str, Any]:
    """Compare unsteered corporate assistant vs Aura PAD-steered response."""
    pipeline = get_pipeline()
    try:
        return await pipeline.compare_turn(
            user_message=req.message,
            provider=req.provider,
            model=req.model,
            api_key=req.api_key,
            base_url=req.base_url,
            preset=req.preset,
            emoji_intensity=req.emoji_intensity,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Comparison pipeline error: {exc}") from exc


@router.post("/evaluate")
async def evaluate_response(req: EvaluateRequest) -> dict[str, Any]:
    pipeline = get_pipeline()
    safety = pipeline.safety_gate.check_input(req.user_message)
    ua, ae, stim = pipeline.classifier.analyze_multidimensional(req.user_message)
    state = pipeline.state_machine.step(pipeline.state_machine.initial_state(), stim)
    occ = pipeline.appraiser.appraise(stim, state.pad)
    state.occ_emotion = occ.emotion
    report = pipeline.evaluator.evaluate(
        req.response_text, state, stim, emoji_intensity=req.emoji_intensity
    )
    return {
        "safety": safety.to_dict(),
        "user_affect": ua.to_dict(),
        "assistant_expression": ae.to_dict(),
        "stimulus": stim.to_dict(),
        "occ": occ.to_dict(),
        "state": state.to_dict(),
        "evaluation": report.to_dict(),
    }


@router.post("/judge")
async def judge_response(req: EvaluateRequest) -> dict[str, Any]:
    pipeline = get_pipeline()
    ua, _, stim = pipeline.classifier.analyze_multidimensional(req.user_message)
    state = pipeline.state_machine.step(pipeline.state_machine.initial_state(), stim)
    judge = AffectiveJudge(llm=pipeline.llm)
    scorecard = await judge.score_response(
        user_message=req.user_message,
        response_text=req.response_text,
        user_affect=ua,
        state=state,
        stimulus=stim,
        provider=req.provider,
        model=req.model,
        api_key=req.api_key,
    )
    return {"user_affect": ua.to_dict(), "judge": scorecard.to_dict()}


@router.post("/compare/vote")
async def submit_ab_vote(req: ABVoteRequest) -> dict[str, Any]:
    store = get_store()
    vote_id = store.save_ab_vote(
        prompt=req.prompt,
        reply_a=req.reply_a,
        reply_b=req.reply_b,
        aura_label=req.aura_label,
        winner=req.winner,
        notes=req.notes,
    )
    return {"vote_id": vote_id, "summary": store.get_ab_vote_summary()}


@router.get("/compare/stats")
async def get_ab_stats() -> dict[str, Any]:
    return get_store().get_ab_vote_summary()


@router.post("/chat/stream")
async def chat_stream(
    req: ChatRequest,
    user_id: str = Depends(get_optional_user_id),
) -> StreamingResponse:
    pipeline = get_pipeline()

    async def event_generator():
        try:
            async for sse_chunk in pipeline.stream_turn(
                user_message=req.message,
                session_id=req.session_id,
                provider=req.provider,
                model=req.model,
                api_key=req.api_key,
                base_url=req.base_url,
                preset=req.preset,
                alpha=req.alpha,
                decay=req.decay,
                emoji_intensity=req.emoji_intensity,
                double_text=req.double_text,
                studio_override=req.studio_override,
                user_id=user_id,
            ):
                yield sse_chunk
        except Exception as exc:
            yield f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.post("/plugin/steer")
async def plugin_steer(
    req: PluginSteerRequest,
    user_id: str = Depends(get_optional_user_id),
) -> dict[str, Any]:
    """Browser extension helper: computes PAD+OCC mood + safety gate and returns a compact steering prefix."""
    pipeline = get_pipeline()
    ctx = await pipeline.prepare_turn(
        user_message=req.user_message,
        session_id=req.session_id,
        preset=req.preset,
        emoji_intensity=req.emoji_intensity,
        user_id=user_id,
    )
    next_state: AffectiveState = ctx["next_state"]
    safety = ctx["safety"]
    pipeline.store.update_state(ctx["sid"], next_state)
    state_dict = next_state.to_dict()

    if safety.crisis_triggered or next_state.crisis_active:
        steering_block = (
            "[SAFETY OVERRIDE: Potential emotional crisis detected. Use 0 emojis, drop all playful persona, "
            "respond with calm empathy, and provide verified crisis support helpline numbers.]\n\n"
        )
    elif next_state.persona_studio.tone_lock or next_state.persona_studio.emoji_frequency <= 0.05:
        steering_block = (
            f"[Aura Affective Tone: {state_dict['archetype_label']} | OCC: {ctx['occ'].emotion} | "
            "Style: Clear, direct, 0 emojis, zero corporate fluff.]\n\n"
        )
    else:
        mem_hint = f" | Context: {ctx['recalled_memories'][0]}" if ctx["recalled_memories"] else ""
        steering_block = (
            f"[Aura Affective Tone: {state_dict['archetype_label']} | "
            f"OCC: {ctx['occ'].emotion} | "
            f"Style: Reply like a warm human friend texting; 1-2 natural emojis "
            f"({''.join(state_dict['preferred_emojis'][:3])}) for casual chat, "
            f"0 emojis for technical/serious queries; no corporate fluff.{mem_hint}]\n\n"
        )

    return {
        "session_id": ctx["sid"],
        "steered_prompt": steering_block + req.user_message,
        "steering_header": steering_block.strip(),
        "state": state_dict,
        "occ": ctx["occ"].to_dict(),
        "safety": safety.to_dict(),
    }


@router.post("/plugin/sanitize")
async def plugin_sanitize(
    req: PluginSanitizeRequest,
    user_id: str = Depends(get_optional_user_id),
) -> dict[str, Any]:
    """Browser extension helper: sanitizes an existing ChatGPT/Claude/Gemini response."""
    pipeline = get_pipeline()
    session = pipeline.store.get_or_create_session(req.session_id, user_id=user_id)
    state = AffectiveState.from_dict(session["state"])
    stimulus = pipeline.classifier.classify_heuristic(req.user_message)
    sanitizer = OutputSanitizer()
    cleaned = sanitizer.sanitize(
        req.raw_response, state, stimulus, emoji_intensity=req.emoji_intensity
    )
    return {"sanitized_response": cleaned, "state": state.to_dict()}


@router.websocket("/ws/{session_id}")
async def websocket_chat(websocket: WebSocket, session_id: str) -> None:
    await websocket.accept()
    pipeline = get_pipeline()
    try:
        while True:
            raw = await websocket.receive_text()
            payload = json.loads(raw)
            result = await pipeline.process_turn(
                user_message=payload["message"],
                session_id=session_id,
                provider=payload.get("provider"),
                model=payload.get("model"),
                api_key=payload.get("api_key"),
                base_url=payload.get("base_url"),
                preset=payload.get("preset"),
                alpha=payload.get("alpha"),
                decay=payload.get("decay"),
                emoji_intensity=payload.get("emoji_intensity", "normal"),
            )
            await websocket.send_json(
                {
                    "session_id": result.session_id,
                    "message_id": result.message_id,
                    "reply": result.reply,
                    "state": result.state,
                    "stimulus": result.stimulus,
                    "occ": result.occ,
                    "provider": result.provider,
                    "model": result.model,
                }
            )
    except WebSocketDisconnect:
        return


@router.post("/voice/prosody")
async def voice_prosody(
    req: VoiceProsodyRequest,
    user_id: str = Depends(get_optional_user_id),
) -> dict[str, Any]:
    """Compile continuous PAD+emoji prosody, SSML, and optional neural TTS audio."""
    pipeline = get_pipeline()
    sess = pipeline.store.get_or_create_session(req.session_id, user_id=user_id)
    state = AffectiveState.from_dict(sess["state"])
    stim = pipeline.classifier.classify_heuristic(req.user_message) if req.user_message else None
    prosody = compile_voice_prosody(state, req.text, stimulus=stim)
    voice_svc = VoicePipelineService()
    synth = await voice_svc.synthesize_speech(
        req.text, prosody=prosody, provider=req.tts_provider, voice_id=req.voice_id
    )
    return {"session_id": sess["session_id"], **synth}


@router.post("/voice/turn")
async def voice_turn(
    req: VoiceTurnRequest,
    user_id: str = Depends(get_optional_user_id),
) -> dict[str, Any]:
    """Multimodal Voice Turn: optional Whisper STT -> AffectivePipeline -> Prosody/SSML + optional Neural TTS."""
    pipeline = get_pipeline()
    voice_svc = VoicePipelineService()
    transcript = (req.message or "").strip()
    stt_info: dict[str, Any] = {"stt_provider": "text_input"}

    if not transcript and req.audio_b64:
        try:
            raw_audio = base64.b64decode(req.audio_b64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 audio payload: {exc}") from exc
        stt_info = await voice_svc.transcribe_audio(raw_audio, filename=req.audio_filename)
        transcript = stt_info.get("text", "").strip()

    if not transcript:
        raise HTTPException(status_code=400, detail="Provide 'message' or base64 'audio_b64' with Whisper STT configured.")

    res = await pipeline.process_turn(
        user_message=transcript,
        session_id=req.session_id,
        provider=req.provider,
        model=req.model,
        api_key=req.api_key,
        preset=req.preset,
        user_id=user_id,
    )
    st = AffectiveState.from_dict(res.state)
    prosody = compile_voice_prosody(st, res.reply)
    synth = (
        await voice_svc.synthesize_speech(
            res.reply, prosody=prosody, provider=req.tts_provider, voice_id=req.voice_id
        )
        if req.synthesize_audio
        else {"tts_provider": "disabled", "prosody": prosody.to_dict()}
    )
    return {
        "session_id": res.session_id,
        "transcript": transcript,
        "stt": stt_info,
        "reply": res.reply,
        "state": res.state,
        "occ": res.occ,
        "safety": res.safety,
        **synth,
    }


@router.websocket("/ws/voice/{session_id}")
async def websocket_voice_stream(websocket: WebSocket, session_id: str) -> None:
    """Real-time expressive voice WebSocket emitting text tokens + PAD SSML prosody."""
    await websocket.accept()
    pipeline = get_pipeline()
    voice_svc = VoicePipelineService()
    try:
        while True:
            raw = await websocket.receive_text()
            payload = json.loads(raw)
            msg = str(payload.get("message") or "").strip()
            if not msg and payload.get("audio_b64"):
                stt = await voice_svc.transcribe_audio(base64.b64decode(payload["audio_b64"]))
                msg = stt.get("text", "").strip()
            if not msg:
                await websocket.send_json({"event": "error", "detail": "Empty voice turn message"})
                continue

            res = await pipeline.process_turn(
                user_message=msg,
                session_id=session_id,
                provider=payload.get("provider"),
                model=payload.get("model"),
                api_key=payload.get("api_key"),
                preset=payload.get("preset"),
            )
            prosody = compile_voice_prosody(AffectiveState.from_dict(res.state), res.reply)
            await websocket.send_json(
                {
                    "event": "voice_turn",
                    "session_id": res.session_id,
                    "reply": res.reply,
                    "state": res.state,
                    "occ": res.occ,
                    "safety": res.safety,
                    "prosody": prosody.to_dict(),
                }
            )
    except WebSocketDisconnect:
        return


@router.post("/integrations/discord/interactions")
async def discord_interactions_webhook(payload: dict[str, Any]) -> dict[str, Any]:
    adapter = DiscordAffectiveAdapter(pipeline=get_pipeline())
    return await adapter.handle_interaction(payload)


@router.post("/integrations/slack/events")
async def slack_events_webhook(request: Request) -> dict[str, Any]:
    raw_body = await request.body()
    ts = request.headers.get("X-Slack-Request-Timestamp")
    sig = request.headers.get("X-Slack-Signature")
    if not SlackAffectiveAdapter.verify_signature(raw_body, ts, sig):
        raise HTTPException(status_code=401, detail="Invalid Slack signature")
    payload = json.loads(raw_body.decode("utf-8"))
    adapter = SlackAffectiveAdapter(pipeline=get_pipeline())
    return await adapter.handle_event_payload(payload, deliver_reply=bool(payload.get("_deliver", False)))


@router.get("/integrations/whatsapp/webhook")
async def whatsapp_verify_webhook(
    hub_mode: str | None = Query(default=None, alias="hub.mode"),
    hub_verify_token: str | None = Query(default=None, alias="hub.verify_token"),
    hub_challenge: str | None = Query(default=None, alias="hub.challenge"),
) -> Response:
    ok, challenge = WhatsAppAffectiveAdapter.verify_webhook(hub_mode, hub_verify_token, hub_challenge)
    if not ok:
        raise HTTPException(status_code=403, detail="Invalid WhatsApp webhook verify token")
    return Response(content=challenge, media_type="text/plain")


@router.post("/integrations/whatsapp/webhook")
async def whatsapp_events_webhook(payload: dict[str, Any]) -> dict[str, Any]:
    adapter = WhatsAppAffectiveAdapter(pipeline=get_pipeline())
    return await adapter.handle_webhook_payload(payload, deliver_reply=bool(payload.get("_deliver", False)))
