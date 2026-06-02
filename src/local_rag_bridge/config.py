"""Configuration loading: YAML file + env vars + CLI overrides."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


LLMBackend = Literal["ollama", "llamacpp", "vllm"]
EmbedBackend = Literal["ollama", "sentence", "fastembed"]


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"
    api_key: Optional[str] = None  # if set, clients must send matching Authorization


class LLMConfig(BaseModel):
    backend: LLMBackend = "ollama"
    base_url: str = "http://localhost:11434"
    default_model: str = "llama3"
    timeout_seconds: float = 120.0


class EmbeddingConfig(BaseModel):
    backend: EmbedBackend = "ollama"
    base_url: str = "http://localhost:11434"
    default_model: str = "nomic-embed-text"
    timeout_seconds: float = 60.0


class BridgeConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LRB_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    server: ServerConfig = Field(default_factory=ServerConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BridgeConfig":
        path = Path(path)
        if not path.exists():
            return cls()
        with path.open() as f:
            data = yaml.safe_load(f) or {}
        return cls(**data)


def write_default_config(path: str | Path) -> None:
    """Write a starter config.yaml with the default settings."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    default = {
        "server": {"host": "0.0.0.0", "port": 8000, "log_level": "info"},
        "llm": {
            "backend": "ollama",
            "base_url": "http://localhost:11434",
            "default_model": "llama3",
        },
        "embedding": {
            "backend": "ollama",
            "base_url": "http://localhost:11434",
            "default_model": "nomic-embed-text",
        },
    }
    with path.open("w") as f:
        yaml.safe_dump(default, f, sort_keys=False)
