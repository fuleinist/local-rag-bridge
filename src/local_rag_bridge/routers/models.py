"""OpenAI-compatible /v1/models router."""
from __future__ import annotations

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse


router = APIRouter()


@router.get("/v1/models")
async def list_models(
    request: Request,
    type: str = Query(
        "all",
        pattern="^(all|llm|embed)$",
        description="Filter by model type: 'llm' (LLM backend only), 'embed' (embedding provider only), or 'all' (merged; default).",
    ),
):
    backend = request.app.state.llm
    embed = request.app.state.embedding
    include_llm = type in ("all", "llm")
    include_embed = type in ("all", "embed")
    out: list[dict] = []
    if include_llm:
        try:
            for m in await backend.list_models():
                out.append({"id": m.id, "object": "model", "owned_by": m.owned_by})
        except Exception:
            pass
    if include_embed:
        try:
            for name in await embed.list_models():
                out.append({"id": name, "object": "model", "owned_by": embed.name})
        except Exception:
            pass
    # Default fallback only when both backends were queried — keeps explicit
    # `?type=llm`/`?type=embed` responses honest if the requested backend is
    # unreachable (we don't want to silently inject the other category's model).
    if not out and type == "all":
        out.append({"id": backend.default_model, "object": "model", "owned_by": backend.name})
    return JSONResponse({"object": "list", "data": out})
