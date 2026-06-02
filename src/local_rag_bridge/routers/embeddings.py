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

    usage = {"prompt_tokens": sum(len(t.split()) for t in texts), "total_tokens": sum(len(t.split()) for t in texts)}
    return JSONResponse(
        {
            "object": "list",
            "data": data,
            "model": body.model,
            "usage": usage,
        }
    )
