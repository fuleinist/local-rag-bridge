"""LlamaIndex compatibility helper.

Constructs an `OpenAILike` LLM from LlamaIndex pointed at the bridge.
"""
from __future__ import annotations


def is_llamaindex_available() -> bool:
    try:
        import llama_index  # noqa: F401
        return True
    except ImportError:
        return False


def make_llm(
    base_url: str = "http://localhost:8000/v1",
    model: str = "llama3",
    api_key: str = "not-needed",
    temperature: float = 0.7,
    context_window: int = 4096,
    **kwargs,
):
    """Return a LlamaIndex `OpenAILike` LLM pointed at the bridge.

    Requires `llama-index-llms-openai-like` to be installed.
    """
    if not is_llamaindex_available():
        raise ImportError(
            "llama-index is not installed. Run: pip install llama-index llama-index-llms-openai-like"
        )
    try:
        from llama_index.llms.openai_like import OpenAILike
    except ImportError as e:
        raise ImportError(
            "llama-index-llms-openai-like is not installed. "
            "Run: pip install llama-index-llms-openai-like"
        ) from e
    return OpenAILike(
        api_base=base_url,
        api_key=api_key,
        model=model,
        temperature=temperature,
        context_window=context_window,
        is_chat_model=True,
        **kwargs,
    )
