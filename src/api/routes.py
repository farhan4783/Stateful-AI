"""REST, SSE streaming, and WebSocket routes for Project AffectiveAI."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.engine.pipeline import AffectivePipeline
from src.memory.session_store import SessionStore

router = APIRouter(prefix="/api", tags=["affective"])


def get_store() -> SessionStore:
    return SessionStore()


def get_pipeline() -> AffectivePipeline:
    return AffectivePipeline(store=get_store())


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = None
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None


class CreateSessionRequest(BaseModel):
    title: str = "New Chat"


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "affective-ai"}


@router.get("/sessions")
async def list_sessions() -> dict[str, Any]:
    store = get_store()
    return {"sessions": store.list_sessions()}


@router.post("/sessions")
async def create_session(body: CreateSessionRequest | None = None) -> dict[str, Any]:
    store = get_store()
    title = body.title if body else "New Chat"
    return store.create_session(title=title)


@router.get("/sessions/{session_id}")
async def get_session(session_id: str) -> dict[str, Any]:
    store = get_store()
    session = store.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str) -> dict[str, bool]:
    store = get_store()
    deleted = store.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"deleted": True}


@router.get("/sessions/{session_id}/export")
async def export_training_data(session_id: str) -> Response:
    store = get_store()
    session = store.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    jsonl = store.export_training_jsonl(session_id)
    return Response(
        content=jsonl,
        media_type="application/x-ndjson",
        headers={
            "Content-Disposition": f'attachment; filename="affective_{session_id}.jsonl"'
        },
    )


@router.post("/chat")
async def chat(req: ChatRequest) -> dict[str, Any]:
    pipeline = get_pipeline()
    try:
        result = await pipeline.process_turn(
            user_message=req.message,
            session_id=req.session_id,
            provider=req.provider,
            model=req.model,
            api_key=req.api_key,
            base_url=req.base_url,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM pipeline error: {exc}") from exc

    return {
        "session_id": result.session_id,
        "reply": result.reply,
        "raw_reply": result.raw_reply,
        "state": result.state,
        "stimulus": result.stimulus,
        "system_prompt": result.system_prompt,
        "provider": result.provider,
        "model": result.model,
    }


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    pipeline = get_pipeline()

    async def event_generator():
        try:
            result = await pipeline.process_turn(
                user_message=req.message,
                session_id=req.session_id,
                provider=req.provider,
                model=req.model,
                api_key=req.api_key,
                base_url=req.base_url,
            )
            yield f"event: meta\ndata: {json.dumps({'session_id': result.session_id, 'state': result.state, 'stimulus': result.stimulus, 'provider': result.provider, 'model': result.model})}\n\n"
            words = result.reply.split(" ")
            for i, word in enumerate(words):
                token = word + (" " if i < len(words) - 1 else "")
                yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"
            yield f"event: done\ndata: {json.dumps({'reply': result.reply})}\n\n"
        except Exception as exc:
            yield f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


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
            )
            await websocket.send_json(
                {
                    "session_id": result.session_id,
                    "reply": result.reply,
                    "state": result.state,
                    "stimulus": result.stimulus,
                    "provider": result.provider,
                    "model": result.model,
                }
            )
    except WebSocketDisconnect:
        return
