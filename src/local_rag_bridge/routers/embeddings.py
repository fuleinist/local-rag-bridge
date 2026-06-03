"""OpenAI-compatible /v1/embeddings router."""
from __future__ import annotations

import time
import uuid
from typing import Any, Optional, Union

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field


router = APIRouter()


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    input: Union[str, list[str]]
    model: str
    user: Optional[str] = None
    encoding_format: str = "float"


@router.post("/v1/embeddings")
async def embeddings(body: EmbeddingRequest, request: Request):
    provider = request.app.state.embedding
    texts = [body.input] if isinstance(body.input, str) else list(body.input)
    if not texts:
        raise HTTPException(status_code=400, detail="input must not be empty")

    try:
        vecs = await provider.aembed(texts, model=body.model)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Embedding backend error: {e}") from e

    data = []
    for i, v in enumerate(vecs):
        data.append({"object": "embedding", "embedding": v, "index": i})

    # Rough char-based token estimate: ~4 chars per token is the standard
    # approximation for English; for whitespace-delimited scripts (CJK, Thai)
    # it is much closer to reality than `text.split()`, which under-counts to 1
    # for any whitespace-free input. Not exact, but stable across scripts.
    total_tokens = sum(max(1, len(t) // 4) for t in texts)
    usage = {"prompt_tokens": total_tokens, "total_tokens": total_tokens}
    return JSONResponse(
        {
            "object": "list",
            "data": data,
            "model": body.model,
            "usage": usage,
        }
    )
