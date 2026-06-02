"""Backend registry and factory."""
from __future__ import annotations

from .base import LLMBackend
from .llamacpp import LlamaCppBackend
from .ollama import OllamaBackend
from .vllm import VLLMBackend


_REGISTRY: dict[str, type[LLMBackend]] = {
    "ollama": OllamaBackend,
    "llamacpp": LlamaCppBackend,
    "vllm": VLLMBackend,
}


def make_backend(backend: str, base_url: str, default_model: str, timeout: float = 120.0) -> LLMBackend:
    cls = _REGISTRY.get(backend)
    if cls is None:
        raise ValueError(
            f"Unknown LLM backend: {backend!r}. Choose from: {sorted(_REGISTRY)}"
        )
    return cls(base_url=base_url, default_model=default_model, timeout=timeout)


__all__ = ["LLMBackend", "OllamaBackend", "LlamaCppBackend", "VLLMBackend", "make_backend"]
