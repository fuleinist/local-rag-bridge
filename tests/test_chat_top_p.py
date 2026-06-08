"""Tests for top_p forwarding in /v1/chat/completions.

The OpenAI-compatible /v1/chat/completions endpoint accepts `top_p` (nucleus
sampling). The bridge must forward it to the underlying backend; if it is
silently dropped, callers who set top_p get the backend default and behave
inconsistently across providers.

These tests pin the contract: the bridge MUST pass `top_p` from the request
to the Ollama /api/chat payload as `options.top_p`.
"""
from __future__ import annotations

import pytest
import respx
from fastapi.testclient import TestClient

from local_rag_bridge.config import BridgeConfig, LLMConfig
from local_rag_bridge.main import create_app


OLLAMA_URL = "http://mock-ollama:11434"


def _client() -> TestClient:
    cfg = BridgeConfig(
        llm=LLMConfig(
            backend="ollama",
            base_url=OLLAMA_URL,
            default_model="llama3",
        )
    )
    return TestClient(create_app(cfg))


_OLLAMA_CHAT_RESPONSE = {
    "model": "llama3",
    "message": {"role": "assistant", "content": "hi"},
    "done": True,
    "prompt_eval_count": 1,
    "eval_count": 1,
}


def test_chat_router_passes_top_p_to_ollama_payload():
    """top_p from the request body must reach Ollama as options.top_p."""
    with respx.mock(base_url=OLLAMA_URL) as mock:
        route = mock.post("/api/chat").mock(
            return_value=respx.MockResponse(200, json=_OLLAMA_CHAT_RESPONSE)
        )
        with _client() as c:
            r = c.post(
                "/v1/chat/completions",
                json={
                    "model": "llama3",
                    "messages": [{"role": "user", "content": "hi"}],
                    "top_p": 0.25,
                },
            )
    assert r.status_code == 200, r.text
    assert route.called, "Ollama /api/chat was not called"
    sent = route.calls.last.request
    import json as _json
    payload = _json.loads(sent.content)
    assert payload["options"].get("top_p") == 0.25, (
        f"top_p not forwarded to Ollama; got payload: {payload}"
    )


def test_chat_router_default_top_p_is_one():
    """When the request omits top_p, the bridge passes 1.0 (OpenAI default)."""
    with respx.mock(base_url=OLLAMA_URL) as mock:
        route = mock.post("/api/chat").mock(
            return_value=respx.MockResponse(200, json=_OLLAMA_CHAT_RESPONSE)
        )
        with _client() as c:
            r = c.post(
                "/v1/chat/completions",
                json={
                    "model": "llama3",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
    assert r.status_code == 200, r.text
    import json as _json
    sent = route.calls.last.request
    payload = _json.loads(sent.content)
    assert payload["options"].get("top_p") == 1.0, (
        f"default top_p not 1.0; got payload: {payload}"
    )


def test_streaming_chat_router_passes_top_p_to_ollama_payload():
    """Streaming requests must also forward top_p (same code path reaches the same payload)."""
    with respx.mock(base_url=OLLAMA_URL) as mock:
        route = mock.post("/api/chat").mock(
            return_value=respx.MockResponse(200, json=_OLLAMA_CHAT_RESPONSE)
        )
        with _client() as c:
            with c.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "llama3",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                    "top_p": 0.5,
                },
            ) as r:
                list(r.iter_lines())
    assert route.called
    import json as _json
    sent = route.calls.last.request
    payload = _json.loads(sent.content)
    assert payload["options"].get("top_p") == 0.5
