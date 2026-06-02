"""Health endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse


router = APIRouter()


@router.get("/health")
async def health(request: Request):
    backend = request.app.state.llm
    embed = request.app.state.embedding
    llm_ok = await backend.health()
    embed_ok = True
    if hasattr(embed, "health"):
        try:
            embed_ok = await embed.health()  # type: ignore[attr-defined]
        except Exception:
            embed_ok = False
    return JSONResponse(
        {
            "status": "ok" if llm_ok else "degraded",
            "llm": {"backend": backend.name, "url": backend.base_url, "reachable": llm_ok},
            "embedding": {"backend": embed.name, "reachable": embed_ok},
        }
    )
