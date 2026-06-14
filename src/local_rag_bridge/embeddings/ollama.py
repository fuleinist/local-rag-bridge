"""Ollama embedding provider — calls /api/embeddings."""
from __future__ import annotations

from typing import Optional

import httpx

from .base import EmbeddingProvider


class OllamaEmbeddings(EmbeddingProvider):
    name = "ollama"

    def __init__(self, base_url: str, default_model: str, timeout: float = 60.0):
        super().__init__(default_model=default_model, base_url=base_url)
        self.timeout = timeout
        self._client: Optional[httpx.Client] = None

    def _ensure_client(self) -> httpx.Client:
        if self._client is None or self._client.is_closed:
            self._client = httpx.Client(timeout=self.timeout)
        return self._client

    def close(self) -> None:
        """Close the underlying HTTP client. Idempotent.

        Called by the FastAPI lifespan handler at shutdown. Safe to call
        when no request has been made yet (``_client`` is still ``None``)
        or when the client is already closed.
        """
        if self._client is not None and not self._client.is_closed:
            self._client.close()

    def embed(self, texts: list[str], model: Optional[str] = None) -> list[list[float]]:
        model = model or self.default_model
        client = self._ensure_client()
        out: list[list[float]] = []
        for text in texts:
            r = client.post(
                f"{self.base_url.rstrip('/')}/api/embeddings",
                json={"model": model, "prompt": text},
            )
            r.raise_for_status()
            data = r.json()
            out.append(data.get("embedding", []))
        return out

    async def aembed(self, texts: list[str], model: Optional[str] = None) -> list[list[float]]:
        import asyncio
        return await asyncio.to_thread(self.embed, texts, model)

    async def list_models(self) -> list[str]:
        try:
            import httpx as _httpx
            async with _httpx.AsyncClient(timeout=10.0) as client:
                r = await client.get(f"{self.base_url.rstrip('/')}/api/tags")
                r.raise_for_status()
                data = r.json()
                return [m["name"] for m in data.get("models", []) if m.get("name")]
        except Exception:
            return []

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            self._client.close()
