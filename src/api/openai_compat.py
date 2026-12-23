"""Drop-in OpenAI-compatible /v1/chat/completions Affective Middleware proxy."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.api.auth import resolve_user_id_from_headers
from src.api.routes import get_pipeline

v1_router = APIRouter(prefix="/v1", tags=["openai-compatible"])


class OpenAIMessage(BaseModel):
    role: str
    content: str


class OpenAIChatCompletionRequest(BaseModel):
    model: str = "aura-affective"
    messages: list[OpenAIMessage] = Field(..., min_length=1)
    stream: bool = False
    user: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


@v1_router.get("/models")
async def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {"id": "aura-affective", "object": "model", "owned_by": "affective-ai"},
            {"id": "aura-hype-coach", "object": "model", "owned_by": "affective-ai"},
            {"id": "aura-night-listener", "object": "model", "owned_by": "affective-ai"},
            {"id": "aura-witty-techie", "object": "model", "owned_by": "affective-ai"},
        ],
    }


def _resolve_preset(model_name: str) -> str:
    m = model_name.lower()
    if "hype" in m:
        return "hype_coach"
    if "night" in m or "listener" in m:
        return "night_listener"
    if "witty" in m or "tech" in m:
        return "witty_techie"
    return "balanced"


@v1_router.post("/chat/completions")
async def openai_chat_completions(
    req: OpenAIChatCompletionRequest,
    x_aura_session_id: str | None = Header(default=None),
    x_aura_provider: str | None = Header(default=None),
    x_aura_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> Any:
    """Allows any OpenAI SDK / app (Cursor, OpenWebUI, LangChain) to use Aura as a drop-in backend."""
    user_msgs = [m.content for m in req.messages if m.role == "user"]
    if not user_msgs:
        raise HTTPException(status_code=400, detail="At least one user message is required.")

    system_msgs = [m.content for m in req.messages if m.role == "system" and m.content.strip()]
    extra_sys = "\n".join(system_msgs) if system_msgs else None

    last_user_message = user_msgs[-1]
    session_id = x_aura_session_id or req.user or "openai-compat-default"
    user_id = resolve_user_id_from_headers(authorization) or "default"
    preset = _resolve_preset(req.model)
    pipeline = get_pipeline()

    if req.stream:
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        async def sse_gen():
            try:
                async for raw_sse in pipeline.stream_turn(
                    user_message=last_user_message,
                    session_id=session_id,
                    provider=x_aura_provider,
                    api_key=x_aura_api_key,
                    preset=preset,
                    temperature=req.temperature,
                    extra_system_context=extra_sys,
                    user_id=user_id,
                ):
                    lines = raw_sse.strip().splitlines()
                    evt = ""
                    data_str = ""
                    for ln in lines:
                        if ln.startswith("event:"):
                            evt = ln[6:].strip()
                        elif ln.startswith("data:"):
                            data_str = ln[5:].strip()
                    if not data_str:
                        continue
                    parsed = json.loads(data_str)
                    if evt == "token":
                        chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [{"index": 0, "delta": {"content": parsed["token"]}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                    elif evt == "done":
                        end_chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        }
                        yield f"data: {json.dumps(end_chunk)}\n\n"
                        yield "data: [DONE]\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'error': {'message': str(exc)}})}\n\n"

        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    try:
        result = await pipeline.process_turn(
            user_message=last_user_message,
            session_id=session_id,
            provider=x_aura_provider,
            api_key=x_aura_api_key,
            preset=preset,
            temperature=req.temperature,
            extra_system_context=extra_sys,
            user_id=user_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Affective proxy error: {exc}") from exc

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.reply},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": len(last_user_message.split()),
            "completion_tokens": len(result.reply.split()),
            "total_tokens": len(last_user_message.split()) + len(result.reply.split()),
        },
        "aura_telemetry": {
            "state": result.state,
            "occ": result.occ,
            "evaluation": result.evaluation,
        },
    }
