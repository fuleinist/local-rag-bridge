"""llama.cpp server backend — talks to llama-server's HTTP API."""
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


class LlamaCppBackend(LLMBackend):
    name = "llamacpp"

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
            return r.status_code == 200
        except Exception:
            return False

    async def list_models(self) -> list[ModelInfo]:
        # llama-server exposes /v1/models when started with --embedding or always
        try:
            client = await self._ensure_client()
            r = await client.get(self._url("/v1/models"))
            if r.status_code == 200:
                data = r.json()
                return [ModelInfo(id=m["id"], owned_by="llamacpp") for m in data.get("data", [])]
        except Exception:
            pass
        # Fallback: report the default model
        return [ModelInfo(id=self.default_model, owned_by="llamacpp")]

    async def chat(
        self,
        messages: list[ChatMessage],
        model: Optional[str] = None,
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> ChatResponse:
        # llama-server /completion takes a prompt string. For chat we flatten
        # messages into a simple prompt template; the server also supports
        # /v1/chat/completions if started with --chat-format.
        prompt = self._messages_to_prompt(messages)
        model = model or self.default_model
        payload = {"prompt": prompt, "temperature": temperature, "stream": False}
        if max_tokens is not None:
            payload["n_predict"] = max_tokens
        client = await self._ensure_client()
        r = await client.post(self._url("/completion"), json=payload)
        r.raise_for_status()
        data = r.json()
        content = data.get("content", "")
        return ChatResponse(
            model=model,
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=content),
                    finish_reason="stop",
                )
            ],
            usage=Usage(),
        )

    async def stream_chat(
        self,
        messages: list[ChatMessage],
        model: Optional[str] = None,
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> AsyncIterator[ChatChunk]:
        prompt = self._messages_to_prompt(messages)
        model = model or self.default_model
        payload = {"prompt": prompt, "temperature": temperature, "stream": True}
        if max_tokens is not None:
            payload["n_predict"] = max_tokens
        client = await self._ensure_client()
        async with client.stream("POST", self._url("/completion"), json=payload) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.strip() or not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    break
                try:
                    data = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue
                content = data.get("content", "")
                stop = data.get("stop", False)
                yield ChatChunk(
                    model=model,
                    choices=[
                        ChatChunkChoice(
                            index=0,
                            delta=ChatChunkDelta(content=content or None),
                            finish_reason="stop" if stop else None,
                        )
                    ],
                )

    def _messages_to_prompt(self, messages: list[ChatMessage]) -> str:
        # Naive ChatML-ish prompt. llama-server may apply its own chat template
        # if --chat-format is set; this fallback is fine for raw /completion.
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m.role}\n{m.content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return "".join(parts)
