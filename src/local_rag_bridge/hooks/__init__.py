"""Compatibility hooks for LangChain and LlamaIndex.

These helpers construct objects that point at the bridge instead of OpenAI.
They degrade gracefully if the optional frameworks aren't installed.
"""
from .langchain import make_chat_model, is_langchain_available
from .llamaindex import make_llm, is_llamaindex_available

__all__ = [
    "make_chat_model",
    "is_langchain_available",
    "make_llm",
    "is_llamaindex_available",
]
