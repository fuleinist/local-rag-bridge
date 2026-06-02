"""LangChain compatibility helper.

Constructs a `ChatOpenAI` from `langchain_openai` configured to talk to the bridge.
"""
from __future__ import annotations

from typing import Optional


def is_langchain_available() -> bool:
    try:
        import langchain_openai  # noqa: F401
        return True
    except ImportError:
        return False


def make_chat_model(
    base_url: str = "http://localhost:8000/v1",
    model: str = "llama3",
    api_key: str = "not-needed",
    temperature: float = 0.7,
    **kwargs,
):
    """Return a `ChatOpenAI` pointed at the bridge.

    Requires `langchain-openai` to be installed.
    """
    if not is_langchain_available():
        raise ImportError(
            "langchain-openai is not installed. Run: pip install langchain-openai"
        )
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        base_url=base_url,
        api_key=api_key,
        model=model,
        temperature=temperature,
        **kwargs,
    )
