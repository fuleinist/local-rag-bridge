"""Tests for embedding-provider shutdown handling.

The FastAPI lifespan used to close only the LLM backend on shutdown. The
Ollama embedding provider kept a persistent sync httpx.Client that was
never released, leaking the HTTP connection until the process exited.

These tests pin:
- OllamaEmbeddings.close() actually closes the underlying httpx.Client.
- OllamaEmbeddings.close() is safe to call when no request has been made
  yet and when the client is already closed (idempotent).
- The FastAPI lifespan calls close() on the embedding provider when the
  app shuts down.
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from local_rag_bridge.config import BridgeConfig, EmbeddingConfig
from local_rag_bridge.embeddings.ollama import OllamaEmbeddings
from local_rag_bridge.main import create_app


def test_ollama_embedding_close_releases_underlying_client():
    e = OllamaEmbeddings("http://localhost:11434", "nomic-embed-text")
    # Force the lazy client to be created.
    client = e._ensure_client()
    assert not client.is_closed
    e.close()
    assert client.is_closed, "close() should close the underlying httpx.Client"


def test_ollama_embedding_close_is_safe_when_no_request_made():
    e = OllamaEmbeddings("http://localhost:11434", "nomic-embed-text")
    # No request has been made — _client is None. close() must not raise.
    assert e._client is None
    e.close()
    assert e._client is None


def test_ollama_embedding_close_is_idempotent():
    e = OllamaEmbeddings("http://localhost:11434", "nomic-embed-text")
    client = e._ensure_client()
    e.close()
    assert client.is_closed
    # Second close is a no-op, must not raise.
    e.close()
    assert client.is_closed


def test_lifespan_closes_ollama_embedding_client_on_shutdown():
    """When the FastAPI app exits, the embedding provider's client must be closed."""
    cfg = BridgeConfig(
        embedding=EmbeddingConfig(
            backend="ollama",
            base_url="http://localhost:11434",
            default_model="nomic-embed-text",
        )
    )
    app = create_app(cfg)
    with TestClient(app):
        # Eagerly init the embedding client while the app is running.
        embedding = app.state.embedding
        client = embedding._ensure_client()
        assert not client.is_closed
    # After the TestClient context exits, the lifespan teardown has run.
    assert client.is_closed, "embedding provider's httpx.Client should be closed on shutdown"
