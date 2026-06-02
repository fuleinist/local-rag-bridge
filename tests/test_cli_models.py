"""Tests for the `lrb models` CLI command flag handling."""
from __future__ import annotations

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
