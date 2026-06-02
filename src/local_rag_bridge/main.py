"""FastAPI app factory."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from .backends import make_backend
from .config import BridgeConfig
from .embeddings import make_embedding
from .routers import chat as chat_router
from .routers import embeddings as embed_router
from .routers import health as health_router
from .routers import models as models_router


def create_app(config: BridgeConfig | None = None) -> FastAPI:
    cfg = config or BridgeConfig()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.llm = make_backend(
            backend=cfg.llm.backend,
            base_url=cfg.llm.base_url,
            default_model=cfg.llm.default_model,
            timeout=cfg.llm.timeout_seconds,
        )
        app.state.embedding = make_embedding(
            backend=cfg.embedding.backend,
            default_model=cfg.embedding.default_model,
            base_url=cfg.embedding.base_url,
        )
        try:
            yield
        finally:
            close = getattr(app.state.llm, "aclose", None)
            if callable(close):
                await close()

    app = FastAPI(
        title="Local RAG Bridge",
        version="0.1.0",
        description="OpenAI-compatible API for local LLMs (Ollama, llama.cpp, vLLM).",
        lifespan=lifespan,
    )

    app.include_router(chat_router.router)
    app.include_router(embed_router.router)
    app.include_router(models_router.router)
    app.include_router(health_router.router)

    @app.get("/")
    async def root():
        return JSONResponse(
            {
                "service": "local-rag-bridge",
                "version": "0.1.0",
                "llm": {"backend": cfg.llm.backend, "base_url": cfg.llm.base_url, "default_model": cfg.llm.default_model},
                "embedding": {"backend": cfg.embedding.backend, "default_model": cfg.embedding.default_model},
                "endpoints": [
                    "POST /v1/chat/completions",
                    "POST /v1/embeddings",
                    "GET  /v1/models",
                    "GET  /health",
                ],
            }
        )

    return app
