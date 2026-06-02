"""sentence-transformers embedding provider — runs a local model in-process."""
from __future__ import annotations

from typing import Optional

from .base import EmbeddingProvider


class SentenceTransformerEmbeddings(EmbeddingProvider):
    name = "sentence"

    def __init__(self, default_model: str):
        super().__init__(default_model=default_model)
        self._model = None  # lazy-load

    def _ensure_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.default_model)
        return self._model

    def embed(self, texts: list[str], model: Optional[str] = None) -> list[list[float]]:
        m = self._ensure_model()
        vecs = m.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return [v.tolist() for v in vecs]

    async def list_models(self) -> list[str]:
        # We don't enumerate sentence-transformers hub; report the active model
        return [self.default_model]
