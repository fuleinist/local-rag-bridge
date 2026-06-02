"""OpenAI-compatible /v1/models router."""
from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse


router = APIRouter()


@router.get("/v1/models")
async def list_models(request: Request):
    backend = request.app.state.llm
    embed = request.app.state.embedding
    out: list[dict] = []
    try:
        for m in await backend.list_models():
            out.append({"id": m.id, "object": "model", "owned_by": m.owned_by})
    except Exception:
        pass
    try:
        for name in await embed.list_models():
            out.append({"id": name, "object": "model", "owned_by": embed.name})
    except Exception:
        pass
    if not out:
        out.append({"id": backend.default_model, "object": "model", "owned_by": backend.name})
    return JSONResponse({"object": "list", "data": out})
