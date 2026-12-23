"""Main FastAPI application entry point serving API routes, OpenAI /v1 proxy, and Mood Aura Web UI."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.api.openai_compat import v1_router
from src.api.routes import router as affective_router
from src.api.security import SecurityAndRateLimitMiddleware
from src.config import get_emotion_profiles, get_emoji_rules
from src.llm.client import UnifiedLLMClient
from src.memory.episodic import EpisodicMemoryStore
from src.memory.session_store import SessionStore
from src.observability.telemetry import log_structured, metrics

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.started_at = time.time()
    # Validate YAML configs and initialize/prune SQLite stores cleanly on startup
    profiles = get_emotion_profiles()
    rules = get_emoji_rules()
    if "archetypes" not in profiles or "banned_corporate_emojis" not in rules:
        raise RuntimeError("Invalid YAML configuration under config/")
    store = SessionStore()
    episodic = EpisodicMemoryStore(db_path=store.db_path)
    store.cleanup_expired()
    episodic.purge_expired()
    log_structured("aura.server.started", archetypes=len(profiles["archetypes"]))
    try:
        yield
    finally:
        await UnifiedLLMClient.close_http_client()
        log_structured("aura.server.stopped")


app = FastAPI(
    title="Project AffectiveAI",
    description="Industry-Ready Affective Intelligence Middleware (PAD + OCC + SafetyGate + Memory + Eval)",
    version="1.3.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(SecurityAndRateLimitMiddleware)


@app.middleware("http")
async def observability_and_security_headers_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    request.state.request_id = req_id
    start = time.perf_counter()
    is_err = False
    try:
        response = await call_next(request)
        if response.status_code >= 500:
            is_err = True
    except Exception as exc:
        is_err = True
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        metrics.record_request(elapsed_ms, is_error=True)
        log_structured("aura.request.unhandled_error", request_id=req_id, error=str(exc))
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "request_id": req_id},
            headers={"X-Request-ID": req_id},
        )
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    metrics.record_request(elapsed_ms, is_error=is_err)
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


app.include_router(affective_router)
app.include_router(v1_router)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/metrics", include_in_schema=False)
async def prometheus_metrics() -> Response:
    body = metrics.to_prometheus(circuit_breakers=UnifiedLLMClient.circuit_breaker_snapshot())
    return Response(content=body, media_type="text/plain; version=0.0.4; charset=utf-8")


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")
