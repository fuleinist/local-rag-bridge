"""Click-based CLI for local-rag-bridge."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import click
import uvicorn
import yaml
from rich.console import Console

from . import __version__
from .config import BridgeConfig, write_default_config


console = Console()


@click.group()
@click.version_option(__version__, prog_name="lrb")
def main():
    """Local RAG Bridge — OpenAI-compatible API for local LLMs."""


@main.command()
@click.option("--config", "config_path", type=click.Path(), default=None, help="Path to YAML config.")
@click.option("--host", default=None, help="Override server.host.")
@click.option("--port", type=int, default=None, help="Override server.port.")
@click.option("--log-level", default=None, help="Override server.log_level.")
@click.option("--llm-backend", type=click.Choice(["ollama", "llamacpp", "vllm"]), default=None)
@click.option("--llm-base-url", default=None, help="Override llm.base_url.")
@click.option("--llm-model", default=None, help="Override llm.default_model.")
@click.option("--embed-backend", type=click.Choice(["ollama", "sentence", "fastembed"]), default=None)
@click.option("--embed-base-url", default=None, help="Override embedding.base_url.")
@click.option("--embed-model", default=None, help="Override embedding.default_model.")
def serve(config_path, host, port, log_level, llm_backend, llm_base_url, llm_model,
          embed_backend, embed_base_url, embed_model):
    """Run the bridge server."""
    if config_path:
        cfg = BridgeConfig.from_yaml(config_path)
    else:
        cfg = BridgeConfig()

    # Apply CLI overrides
    if host is not None:
        cfg.server.host = host
    if port is not None:
        cfg.server.port = port
    if log_level is not None:
        cfg.server.log_level = log_level
    if llm_backend is not None:
        cfg.llm.backend = llm_backend
    if llm_base_url is not None:
        cfg.llm.base_url = llm_base_url
    if llm_model is not None:
        cfg.llm.default_model = llm_model
    if embed_backend is not None:
        cfg.embedding.backend = embed_backend
    if embed_base_url is not None:
        cfg.embedding.base_url = embed_base_url
    if embed_model is not None:
        cfg.embedding.default_model = embed_model

    console.print(f"[bold green]Starting Local RAG Bridge[/bold green]")
    console.print(f"  LLM:       [cyan]{cfg.llm.backend}[/cyan] @ {cfg.llm.base_url} (default model: {cfg.llm.default_model})")
    console.print(f"  Embedding: [cyan]{cfg.embedding.backend}[/cyan] (default model: {cfg.embedding.default_model})")
    console.print(f"  Server:    [cyan]{cfg.server.host}:{cfg.server.port}[/cyan]")

    # Stash config on the app via env var so the app factory can pick it up
    import os
    # We construct the app eagerly so it has the config baked in.
    from .main import create_app
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port, log_level=cfg.server.log_level)


@main.command()
@click.option("--init", "init_path", type=click.Path(), default=None, help="Write a default config to this path and exit.")
@click.option("--print", "print_cfg", is_flag=True, help="Print the resolved config as JSON.")
@click.option("--config", "config_path", type=click.Path(exists=True), default=None, help="Path to YAML config to load.")
def config(init_path, print_cfg, config_path):
    """View or generate configuration."""
    if init_path:
        write_default_config(init_path)
        console.print(f"[green]Wrote default config to {init_path}[/green]")
        return
    cfg = BridgeConfig.from_yaml(config_path) if config_path else BridgeConfig()
    if print_cfg:
        click.echo(cfg.model_dump_json(indent=2))
    else:
        click.echo(yaml.safe_dump(cfg.model_dump(), sort_keys=False))


@main.command()
@click.option("--config", "config_path", type=click.Path(exists=True), default=None)
@click.option("--llm", "show_llm", is_flag=True, help="Include LLM models in output.")
@click.option("--embed", "show_embed", is_flag=True, help="Include embedding models in output.")
def models(config_path, show_llm, show_embed):
    """List models exposed by the configured backends.

    By default both LLM and embedding models are shown. Pass --llm or --embed
    to include only the selected sections (both flags may be combined).
    """
    import asyncio
    from .backends import make_backend
    from .embeddings import make_embedding

    cfg = BridgeConfig.from_yaml(config_path) if config_path else BridgeConfig()
    show_any = show_llm or show_embed

    async def go():
        out = {}
        if show_llm or not show_any:
            llm = make_backend(cfg.llm.backend, cfg.llm.base_url, cfg.llm.default_model)
            try:
                out["llm"] = [m.id for m in await llm.list_models()]
            except Exception as e:
                out["llm"] = [f"error: {e}"]
            finally:
                close = getattr(llm, "aclose", None)
                if callable(close):
                    await close()
        if show_embed or not show_any:
            embed = make_embedding(cfg.embedding.backend, cfg.embedding.default_model, cfg.embedding.base_url)
            try:
                out["embedding"] = await embed.list_models()
            except Exception as e:
                out["embedding"] = [f"error: {e}"]
            finally:
                close = getattr(embed, "close", None)
                if callable(close):
                    close()
        return out

    out = asyncio.run(go())
    click.echo(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
