"""Ollama backend — talks to Ollama's HTTP API."""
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


class OllamaBackend(LLMBackend):
    name = "ollama"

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
            r = await client.get(self._url("/api/tags"))
            return r.status_code == 200
        except Exception:
            return False

    async def list_models(self) -> list[ModelInfo]:
        try:
            client = await self._ensure_client()
            r = await client.get(self._url("/api/tags"))
            r.raise_for_status()
            data = r.json()
        except Exception:
            return []
        models = []
        for m in data.get("models", []):
            name = m.get("name") or m.get("model") or ""
            if not name:
                continue
            models.append(ModelInfo(id=name, owned_by="ollama"))
        return models

    async def chat(
        self,
        messages: list[ChatMessage],
        model: Optional[str] = None,
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> ChatResponse:
        model = model or self.default_model
        payload = {
            "model": model,
            "messages": [m.__dict__ for m in messages],
            "stream": False,
            "options": {"temperature": temperature, "top_p": kwargs.get("top_p", 1.0)},
        }
        if max_tokens is not None:
            payload["options"]["num_predict"] = max_tokens
        client = await self._ensure_client()
        r = await client.post(self._url("/api/chat"), json=payload)
        r.raise_for_status()
        data = r.json()
        msg = data.get("message", {})
        content = msg.get("content", "")
        eval_count = data.get("eval_count", 0) or 0
        prompt_eval_count = data.get("prompt_eval_count", 0) or 0
        return ChatResponse(
            model=model,
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=content),
                    finish_reason="stop",
                )
            ],
            usage=Usage(
                prompt_tokens=prompt_eval_count,
                completion_tokens=eval_count,
                total_tokens=prompt_eval_count + eval_count,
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
            "stream": True,
            "options": {"temperature": temperature, "top_p": kwargs.get("top_p", 1.0)},
        }
        if max_tokens is not None:
            payload["options"]["num_predict"] = max_tokens
        client = await self._ensure_client()
        async with client.stream("POST", self._url("/api/chat"), json=payload) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                msg = data.get("message", {})
                content = msg.get("content", "")
                done = data.get("done", False)
                yield ChatChunk(
                    model=model,
                    choices=[
                        ChatChunkChoice(
                            index=0,
                            delta=ChatChunkDelta(
                                role="assistant" if content else None,
                                content=content or None,
                            ),
                            finish_reason="stop" if done else None,
                        )
                    ],
                )
                if done:
                    break
