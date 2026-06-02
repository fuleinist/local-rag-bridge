"""Smoke tests for the bridge — don't require a real backend."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from local_rag_bridge.config import BridgeConfig, write_default_config
from local_rag_bridge.main import create_app
from local_rag_bridge.backends import make_backend
from local_rag_bridge.embeddings import make_embedding


def test_config_default():
    cfg = BridgeConfig()
    assert cfg.server.port == 8000
    assert cfg.llm.backend == "ollama"
    assert cfg.embedding.backend == "ollama"


def test_write_default_config(tmp_path):
    path = tmp_path / "config.yaml"
    write_default_config(path)
    cfg = BridgeConfig.from_yaml(path)
    assert cfg.llm.backend == "ollama"
    assert cfg.server.port == 8000


def test_make_backend_ollama():
    b = make_backend("ollama", "http://localhost:11434", "llama3")
    assert b.name == "ollama"
    assert b.default_model == "llama3"


def test_make_backend_llamacpp():
    b = make_backend("llamacpp", "http://localhost:8080", "llama")
    assert b.name == "llamacpp"


def test_make_backend_vllm():
    b = make_backend("vllm", "http://localhost:8001", "mistral")
    assert b.name == "vllm"


def test_make_backend_unknown():
    with pytest.raises(ValueError):
        make_backend("nope", "x", "y")


def test_make_embedding_ollama():
    e = make_embedding("ollama", "nomic-embed-text", "http://localhost:11434")
    assert e.name == "ollama"


def test_make_embedding_unknown():
    with pytest.raises(ValueError):
        make_embedding("notreal", "x", "y")


def test_root_endpoint():
    cfg = BridgeConfig()
    app = create_app(cfg)
    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200
        data = r.json()
        assert data["service"] == "local-rag-bridge"
        assert any("/v1/chat/completions" in e for e in data["endpoints"])


def test_models_endpoint_empty_backend():
    """When the backend isn't reachable, /v1/models still returns the default."""
    cfg = BridgeConfig(llm=__import__("local_rag_bridge.config", fromlist=["LLMConfig"]).LLMConfig(
        base_url="http://127.0.0.1:1",  # nothing listening
        default_model="test-model",
    ))
    app = create_app(cfg)
    with TestClient(app) as client:
        r = client.get("/v1/models")
        assert r.status_code == 200
        data = r.json()
        assert data["object"] == "list"
        # Should at least contain the default
        ids = [m["id"] for m in data["data"]]
        assert "test-model" in ids or any("test-model" in i for i in ids)
