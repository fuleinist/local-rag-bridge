"""fastembed embedding provider — fast, lightweight local embeddings."""
from __future__ import annotations

from typing import Optional

from .base import EmbeddingProvider


class FastEmbedEmbeddings(EmbeddingProvider):
    name = "fastembed"

    def __init__(self, default_model: str):
        super().__init__(default_model=default_model)
        self._model = None  # lazy-load

    def _ensure_model(self):
        if self._model is None:
            from fastembed import TextEmbedding
            self._model = TextEmbedding(model_name=self.default_model)
        return self._model

    def embed(self, texts: list[str], model: Optional[str] = None) -> list[list[float]]:
        m = self._ensure_model()
        # fastembed returns a generator of np arrays
        return [v.tolist() for v in m.embed(texts)]

    async def list_models(self) -> list[str]:
        return [self.default_model]
