"""Tests for the `lrb config` CLI command.

The default `lrb config` invocation (no flags) should print the resolved
config in a human-readable form, while `--print` should emit machine-readable
JSON. The original code had both branches print JSON, making `--print` a
silent no-op.
"""
from __future__ import annotations

import json

import yaml
from click.testing import CliRunner

from local_rag_bridge.cli import config


def test_config_default_prints_human_readable_yaml():
    """`lrb config` (no --print) emits YAML, not JSON."""
    runner = CliRunner()
    result = runner.invoke(config, [])
    assert result.exit_code == 0, result.output
    # The output must round-trip as YAML.
    parsed = yaml.safe_load(result.output)
    assert isinstance(parsed, dict)
    # And the output must NOT be JSON.
    with __import__("pytest").raises((json.JSONDecodeError, ValueError)):
        json.loads(result.output)


def test_config_default_contains_resolved_values():
    """The default YAML output includes the resolved config values."""
    runner = CliRunner()
    result = runner.invoke(config, [])
    assert result.exit_code == 0, result.output
    parsed = yaml.safe_load(result.output)
    assert "server" in parsed
    assert "llm" in parsed
    assert "embedding" in parsed
    assert parsed["llm"]["backend"] == "ollama"
    assert parsed["server"]["port"] == 8000


def test_config_print_emits_json():
    """`lrb config --print` emits JSON, matching the help text."""
    runner = CliRunner()
    result = runner.invoke(config, ["--print"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert "server" in data
    assert "llm" in data
    assert "embedding" in data


def test_config_print_and_default_differ():
    """`--print` (JSON) and default (YAML) must produce different output.

    Regression test for the no-op bug where both branches were identical.
    """
    runner = CliRunner()
    default_result = runner.invoke(config, [])
    print_result = runner.invoke(config, ["--print"])
    assert default_result.exit_code == 0
    assert print_result.exit_code == 0
    assert default_result.output != print_result.output, (
        "`lrb config` and `lrb config --print` produced identical output; "
        "the --print flag is a silent no-op."
    )
