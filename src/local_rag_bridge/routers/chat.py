"""OpenAI-compatible /v1/chat/completions router."""
from __future__ import annotations

import json
import time
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from ..backends.base import ChatMessage


router = APIRouter()


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str
    messages: list[dict] = Field(..., description="OpenAI-shaped [{role, content}, ...]")
    temperature: float = 1.0
    max_tokens: Optional[int] = None
    stream: bool = False
    top_p: float = 1.0
    user: Optional[str] = None


def _to_bridge_messages(raw: list[dict]) -> list[ChatMessage]:
    out = []
    for m in raw:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            # Multi-modal / OpenAI structured content — flatten to text only
            content = "".join(
                p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
            )
        out.append(ChatMessage(role=role, content=str(content)))
    return out


def _to_openai_response(resp, request_model: str) -> dict[str, Any]:
    return {
        "id": resp.id,
        "object": resp.object,
        "created": resp.created,
        "model": resp.model or request_model,
        "choices": [
            {
                "index": c.index,
                "message": {"role": c.message.role, "content": c.message.content},
                "finish_reason": c.finish_reason,
            }
            for c in resp.choices
        ],
        "usage": {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "total_tokens": resp.usage.total_tokens,
        },
    }


def _to_openai_chunk(chunk, request_model: str) -> dict[str, Any]:
    return {
        "id": chunk.id,
        "object": chunk.object,
        "created": chunk.created,
        "model": chunk.model or request_model,
        "choices": [
            {
                "index": c.index,
                "delta": {
                    k: v for k, v in {"role": c.delta.role, "content": c.delta.content}.items() if v is not None
                },
                "finish_reason": c.finish_reason,
            }
            for c in chunk.choices
        ],
    }


@router.post("/v1/chat/completions")
async def chat_completions(body: ChatRequest, request: Request):
    backend = request.app.state.llm
    messages = _to_bridge_messages(body.messages)

    if body.stream:
        async def event_stream():
            try:
                async for chunk in backend.stream_chat(
                    messages=messages,
                    model=body.model,
                    temperature=body.temperature,
                    max_tokens=body.max_tokens,
                    top_p=body.top_p,
                ):
                    data = _to_openai_chunk(chunk, body.model)
                    yield f"data: {json.dumps(data)}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as e:  # pragma: no cover
                err = {"error": {"message": str(e), "type": "bridge_error"}}
                yield f"data: {json.dumps(err)}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    try:
        resp = await backend.chat(
            messages=messages,
            model=body.model,
            temperature=body.temperature,
            max_tokens=body.max_tokens,
            top_p=body.top_p,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Backend error: {e}") from e
    return JSONResponse(_to_openai_response(resp, body.model))
