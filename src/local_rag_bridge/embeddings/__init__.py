"""Embedding provider registry and factory."""
from __future__ import annotations

from typing import Optional

from .base import EmbeddingProvider
from .ollama import OllamaEmbeddings


_REGISTRY = {"ollama": OllamaEmbeddings}


def make_embedding(
    backend: str,
    default_model: str,
    base_url: Optional[str] = None,
) -> EmbeddingProvider:
    if backend == "ollama":
        if not base_url:
            raise ValueError("Ollama embeddings require base_url")
        return OllamaEmbeddings(base_url=base_url, default_model=default_model)
    if backend == "sentence":
        from .sentence import SentenceTransformerEmbeddings
        return SentenceTransformerEmbeddings(default_model=default_model)
    if backend == "fastembed":
        from .fastembed import FastEmbedEmbeddings
        return FastEmbedEmbeddings(default_model=default_model)
    raise ValueError(
        f"Unknown embedding backend: {backend!r}. Choose from: ollama, sentence, fastembed"
    )


__all__ = ["EmbeddingProvider", "OllamaEmbeddings", "make_embedding"]
