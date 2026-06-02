"""vLLM backend — vLLM already speaks OpenAI format, so this is a thin proxy."""
from __future__ import annotations

import json
from typing import AsyncIterator, Optional

import httpx

from .base import (
    ChatChunk,
    ChatChunkChoice,
    ChatChunkDelta,
    ChatChoice,
    ChatMessage,
    ChatResponse,
    LLMBackend,
    ModelInfo,
    Usage,
)


class VLLMBackend(LLMBackend):
    name = "vllm"

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    async def _ensure_client(self) -> httpx.AsyncClient:
        if not hasattr(self, "_client") or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    async def aclose(self) -> None:
        if hasattr(self, "_client") and not self._client.is_closed:
            await self._client.aclose()

    async def health(self) -> bool:
        try:
            client = await self._ensure_client()
            r = await client.get(self._url("/health"))
            return r.status_code in (200, 503)  # 503 means vLLM up but not ready
        except Exception:
            return False

    async def list_models(self) -> list[ModelInfo]:
        try:
            client = await self._ensure_client()
            r = await client.get(self._url("/v1/models"))
            r.raise_for_status()
            data = r.json()
            return [ModelInfo(id=m["id"], owned_by="vllm") for m in data.get("data", [])]
        except Exception:
            return []

    async def chat(
        self,
        messages: list[ChatMessage],
        model: Optional[str] = None,
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> ChatResponse:
        # vLLM uses /v1/chat/completions directly — already OpenAI-shaped
        model = model or self.default_model
        payload = {
            "model": model,
            "messages": [m.__dict__ for m in messages],
            "temperature": temperature,
            "stream": False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        client = await self._ensure_client()
        r = await client.post(self._url("/v1/chat/completions"), json=payload)
        r.raise_for_status()
        data = r.json()
        choices = []
        for c in data.get("choices", []):
            choices.append(
                ChatChoice(
                    index=c.get("index", 0),
                    message=ChatMessage(
                        role=c.get("message", {}).get("role", "assistant"),
                        content=c.get("message", {}).get("content", ""),
                    ),
                    finish_reason=c.get("finish_reason", "stop"),
                )
            )
        u = data.get("usage", {})
        return ChatResponse(
            model=data.get("model", model),
            choices=choices,
            usage=Usage(
                prompt_tokens=u.get("prompt_tokens", 0),
                completion_tokens=u.get("completion_tokens", 0),
                total_tokens=u.get("total_tokens", 0),
            ),
        )

    async def stream_chat(
        self,
        messages: list[ChatMessage],
        model: Optional[str] = None,
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> AsyncIterator[ChatChunk]:
        model = model or self.default_model
        payload = {
            "model": model,
            "messages": [m.__dict__ for m in messages],
            "temperature": temperature,
            "stream": True,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        client = await self._ensure_client()
        async with client.stream("POST", self._url("/v1/chat/completions"), json=payload) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                payload_str = line[6:].strip()
                if payload_str == "[DONE]":
                    break
                try:
                    data = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue
                for c in data.get("choices", []):
                    delta = c.get("delta", {})
                    yield ChatChunk(
                        model=data.get("model", model),
                        choices=[
                            ChatChunkChoice(
                                index=c.get("index", 0),
                                delta=ChatChunkDelta(
                                    role=delta.get("role"),
                                    content=delta.get("content"),
                                ),
                                finish_reason=c.get("finish_reason"),
                            )
                        ],
                    )
