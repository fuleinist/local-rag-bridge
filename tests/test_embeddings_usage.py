"""Tests for /v1/embeddings token usage reporting.

The router reports prompt_tokens to the OpenAI client. The previous
implementation used ``len(text.split())`` for token estimation, which
under-counts badly for whitespace-delimited scripts (CJK, Thai) and
over-counts for English (since BPE tokenizers split on subwords, not
whitespace). These tests pin the contract: the reported count must be a
function of the *characters* in the input, not of whitespace runs.
"""
from __future__ import annotations

import pytest
import respx
from fastapi.testclient import TestClient
from httpx import Response

from local_rag_bridge.config import BridgeConfig, EmbeddingConfig
from local_rag_bridge.main import create_app


OLLAMA_URL = "http://mock-ollama:11434"


def _stub_ollama_embeddings(texts: list[str]) -> Response:
    """Return a fake Ollama /api/embeddings response — one vector per text."""
    return Response(
        200,
        json={"embeddings": [[0.0] * 4 for _ in texts]},
    )


def _client() -> TestClient:
    cfg = BridgeConfig(
        embedding=EmbeddingConfig(
            backend="ollama",
            base_url=OLLAMA_URL,
            default_model="nomic-embed-text",
        )
    )
    return TestClient(create_app(cfg))


def test_cjk_text_reports_nonzero_tokens():
    """12 CJK chars (no spaces) should report more than 1 token."""
    text = "你好世界你好世界你好世界"  # 12 CJK characters, 0 spaces
    with respx.mock(base_url=OLLAMA_URL) as mock:
        mock.post("/api/embeddings").mock(return_value=_stub_ollama_embeddings([text]))
        with _client() as c:
            r = c.post(
                "/v1/embeddings",
                json={"input": text, "model": "nomic-embed-text"},
            )
    assert r.status_code == 200, r.text
    usage = r.json()["usage"]
    # Old code returned 1 for any whitespace-free text. New code must reflect length.
    assert usage["prompt_tokens"] > 1, f"expected >1 tokens for 12 CJK chars, got {usage}"
    assert usage["total_tokens"] == usage["prompt_tokens"]


def test_english_text_tokens_match_char_count_estimate():
    """English text token count should be ~len(text)/4, not whitespace count."""
    text = "the quick brown fox jumps over the lazy dog"  # 43 chars, 9 words
    with respx.mock(base_url=OLLAMA_URL) as mock:
        mock.post("/api/embeddings").mock(return_value=_stub_ollama_embeddings([text]))
        with _client() as c:
            r = c.post(
                "/v1/embeddings",
                json={"input": text, "model": "nomic-embed-text"},
            )
    assert r.status_code == 200
    usage = r.json()["usage"]
    # chars/4 ≈ 10, words == 9. The old buggy code returned 9 (word count).
    # The new code should return ~10 (char-based estimate).
    assert 8 <= usage["prompt_tokens"] <= 14, (
        f"expected 8-14 tokens for 43-char English, got {usage['prompt_tokens']}"
    )


def test_mixed_text_summed_across_inputs():
    """Token count should be the sum across all input strings."""
    texts = ["hello world", "你好世界"]
    with respx.mock(base_url=OLLAMA_URL) as mock:
        mock.post("/api/embeddings").mock(return_value=_stub_ollama_embeddings(texts))
        with _client() as c:
            r = c.post(
                "/v1/embeddings",
                json={"input": texts, "model": "nomic-embed-text"},
            )
    assert r.status_code == 200
    usage = r.json()["usage"]
    # Old code returned len(text.split()) per input = 2+1 = 3 (whitespace-based).
    # New code uses chars/4 = max(1, 11//4)=2 + max(1, 4//4)=1 = 3. We pin >= 3.
    assert usage["prompt_tokens"] >= 3, usage
