"""Tests for the `lrb models` CLI command flag handling."""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from click.testing import CliRunner

from local_rag_bridge.cli import models


def test_models_default_shows_both():
    """No flags: include both LLM and embedding sections (no backends reachable => empty lists)."""
    runner = CliRunner()
    result = runner.invoke(models, [])
    assert result.exit_code == 0, result.output
    import json
    data = json.loads(result.output)
    assert "llm" in data
    assert "embedding" in data


def test_models_llm_only():
    """--llm: include LLM section, skip embedding section."""
    runner = CliRunner()
    result = runner.invoke(models, ["--llm"])
    assert result.exit_code == 0, result.output
    import json
    data = json.loads(result.output)
    assert "llm" in data
    assert "embedding" not in data


def test_models_embed_only():
    """--embed: include embedding section, skip LLM section."""
    runner = CliRunner()
    result = runner.invoke(models, ["--embed"])
    assert result.exit_code == 0, result.output
    import json
    data = json.loads(result.output)
    assert "embedding" in data
    assert "llm" not in data


def test_models_both_flags_shows_both():
    """--llm --embed: both flags set => both sections included (regression for empty-output bug)."""
    runner = CliRunner()
    result = runner.invoke(models, ["--llm", "--embed"])
    assert result.exit_code == 0, result.output
    import json
    data = json.loads(result.output)
    assert "llm" in data
    assert "embedding" in data


def test_models_embed_close_called():
    """The embed provider's close() must be called after list_models to avoid HTTP client leaks.

    Regression for https://github.com/fuleinist/local-rag-bridge/issues/3 (Bug 2).
    """
    mock_embed = MagicMock()
    mock_embed.list_models.return_value = ["model-a"]
    mock_embed.close.return_value = None

    with patch("local_rag_bridge.embeddings.make_embedding", return_value=mock_embed):
        runner = CliRunner()
        result = runner.invoke(models, ["--embed"])

    assert result.exit_code == 0, result.output
    mock_embed.close.assert_called_once()


def test_models_llm_aclose_called():
    """The LLM backend's aclose() must be called after list_models."""
    mock_llm = MagicMock()
    mock_llm.list_models.return_value = []
    mock_llm.aclose = AsyncMock()

    with patch("local_rag_bridge.backends.make_backend", return_value=mock_llm):
        runner = CliRunner()
        result = runner.invoke(models, ["--llm"])

    assert result.exit_code == 0, result.output
    mock_llm.aclose.assert_called_once()
