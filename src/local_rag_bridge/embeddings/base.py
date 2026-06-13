"""Embedding provider abstract interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional


class EmbeddingProvider(ABC):
    name: str = "base"

    def __init__(self, default_model: str, base_url: Optional[str] = None):
        self.default_model = default_model
        self.base_url = base_url

    @abstractmethod
    def embed(self, texts: list[str], model: Optional[str] = None) -> list[list[float]]: ...

    async def aembed(self, texts: list[str], model: Optional[str] = None) -> list[list[float]]:
        # Default async impl runs sync in a thread when the subclass is sync-only
        import asyncio
        return await asyncio.to_thread(self.embed, texts, model)

    @abstractmethod
    async def list_models(self) -> list[str]: ...

    async def aclose(self) -> None:
        """Subclass may override to release resources (e.g. HTTP clients)."""
        pass

