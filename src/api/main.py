"""Main FastAPI application entry point serving API routes and the Mood Aura Web UI."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.api.openai_compat import v1_router
from src.api.routes import router as affective_router
from src.api.security import SecurityAndRateLimitMiddleware
from src.observability.telemetry import metrics

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"

app = FastAPI(
    title="Project AffectiveAI",
    description="Industry-Ready Affective Intelligence Middleware (PAD + OCC + SafetyGate + Memory + Eval)",
    version="0.5.0",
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
async def observability_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    start = time.perf_counter()
    is_err = False
    try:
        response = await call_next(request)
        if response.status_code >= 500:
            is_err = True
    except Exception:
        is_err = True
        raise
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        metrics.record_request(elapsed_ms, is_error=is_err)
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response

app.include_router(affective_router)
app.include_router(v1_router)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")
