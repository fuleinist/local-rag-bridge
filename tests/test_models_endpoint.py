"""Tests for the GET /v1/models endpoint, including the ?type= filter."""
from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from local_rag_bridge.config import BridgeConfig, LLMConfig
from local_rag_bridge.main import create_app


class _Model:
    def __init__(self, id, owned_by="llama"):
        self.id = id
        self.owned_by = owned_by


@contextmanager
def models_client(llm_models, embed_models):
    cfg = BridgeConfig(
        llm=LLMConfig(base_url="http://127.0.0.1:1", default_model="llm-default"),
    )
    mock_llm = MagicMock()
    mock_llm.name = "ollama"
    mock_llm.default_model = "llm-default"
    mock_llm.list_models = AsyncMock(return_value=llm_models)
    mock_llm.aclose = AsyncMock(return_value=None)

    mock_embed = MagicMock()
    mock_embed.name = "ollama-embed"
    mock_embed.list_models = AsyncMock(return_value=embed_models)
    mock_embed.aclose = AsyncMock(return_value=None)
    mock_embed.close = MagicMock(return_value=None)

    with patch("local_rag_bridge.main.make_backend", return_value=mock_llm), \
         patch("local_rag_bridge.main.make_embedding", return_value=mock_embed):
        app = create_app(cfg)
        with TestClient(app) as client:
            yield client

def test_models_default_returns_merged():
    llm = [_Model("llama3"), _Model("mistral")]
    embed = ["nomic-embed-text"]
    with models_client(llm, embed) as client:
        r = client.get("/v1/models")
    assert r.status_code == 200
    assert [m["id"] for m in r.json()["data"]] == ["llama3", "mistral", "nomic-embed-text"]


def test_models_type_llm_skips_embedding():
    llm = [_Model("llama3"), _Model("mistral")]
    embed = ["nomic-embed-text"]
    with models_client(llm, embed) as client:
        r = client.get("/v1/models?type=llm")
    assert r.status_code == 200
    assert [m["id"] for m in r.json()["data"]] == ["llama3", "mistral"]


def test_models_type_embed_skips_llm():
    llm = [_Model("llama3"), _Model("mistral")]
    embed = ["nomic-embed-text", "mxbai-embed-large"]
    with models_client(llm, embed) as client:
        r = client.get("/v1/models?type=embed")
    assert r.status_code == 200
    assert [m["id"] for m in r.json()["data"]] == ["nomic-embed-text", "mxbai-embed-large"]


def test_models_invalid_type_returns_422():
    with models_client([_Model("llama3")], ["nomic-embed-text"]) as client:
        r = client.get("/v1/models?type=bogus")
    assert r.status_code == 422


def test_models_type_llm_no_fallback_when_empty():
    with models_client([], ["nomic-embed-text"]) as client:
        r = client.get("/v1/models?type=llm")
    assert r.status_code == 200
    assert r.json()["data"] == []


def test_models_type_embed_no_fallback_when_empty():
    with models_client([_Model("llama3")], []) as client:
        r = client.get("/v1/models?type=embed")
    assert r.status_code == 200
    assert r.json()["data"] == []


def test_models_default_all_empty_falls_back_to_llm_default():
    with models_client([], []) as client:
        r = client.get("/v1/models")
    assert r.status_code == 200
    assert "llm-default" in [m["id"] for m in r.json()["data"]]
