# Local RAG Bridge — SPEC

## 1. Vision

Drop-in OpenAI-compatible API server that routes to local LLM backends. Existing LangChain / LlamaIndex / raw HTTP code keeps working unchanged — just point the `base_url` at the bridge.

## 2. Functional Requirements

### 2.1 Endpoints (OpenAI-compatible)

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/v1/chat/completions` | OpenAI chat completions (non-stream + streaming) |
| POST | `/v1/embeddings` | OpenAI embeddings |
| GET  | `/v1/models` | List available models |
| GET  | `/health` | Bridge + backend health |
| GET  | `/` | Service info banner |

All endpoints accept `Authorization: Bearer <any>` — the bridge does not require a real key.

### 2.2 LLM Backends (pluggable)

- **Ollama** — HTTP at `localhost:11434`, uses `/api/chat` and `/api/generate`
- **llama.cpp** — HTTP server (e.g. `llama-server`), uses `/completion` and `/v1/embeddings`
- **vLLM** — HTTP at `localhost:8000`, uses `/v1/chat/completions` and `/v1/embeddings` (already OpenAI-shaped, so the bridge is a thin proxy that may also map model aliases)

Each backend implements:
```python
async def chat(messages, model, **kwargs) -> ChatResponse
async def stream_chat(messages, model, **kwargs) -> AsyncIterator[Chunk]
async def list_models() -> list[ModelInfo]
```

### 2.3 Embedding Providers (pluggable)

- **Ollama** — `/api/embeddings`
- **sentence-transformers** — local model loaded in-process (optional install)
- **fastembed** — local model via fastembed (optional install)

Each provider implements:
```python
def embed(texts: list[str]) -> list[list[float]]
async def aembed(texts: list[str]) -> list[list[float]]
```

### 2.4 Configuration

- YAML file at `./config.yaml` or path from `--config`
- Env vars prefixed `LRB_` override
- CLI flags override file

### 2.5 CLI

```bash
lrb serve [--config PATH] [--host HOST] [--port PORT] \
          [--llm-backend {ollama,llamacpp,vllm}] \
          [--llm-base-url URL] [--llm-model MODEL] \
          [--embed-backend {ollama,sentence,fastembed}] \
          [--embed-model MODEL]
lrb config [--print] [--init PATH]
lrb models [--llm] [--embed]
lrb version
```

### 2.6 Compatibility Hooks

- `local_rag_bridge.hooks.langchain`: `make_chat_model(base_url, model)` returning LangChain `ChatOpenAI` configured for the bridge
- `local_rag_bridge.hooks.llamaindex`: `make_llm(base_url, model)` returning LlamaIndex `OpenAILike` configured for the bridge
- Hooks degrade gracefully if the optional libs are missing

## 3. Non-Functional

- Python 3.10+
- FastAPI + uvicorn
- Async throughout
- Streaming responses use Server-Sent Events (matches OpenAI)
- Single-file mode: no DB, no external state

## 4. Acceptance Criteria

1. [ ] `pip install -e .` works on a clean venv
2. [ ] `lrb serve` starts uvicorn and listens on port
3. [ ] `/v1/models` returns at least one model from the backend
4. [ ] `/v1/chat/completions` returns OpenAI-shaped JSON
5. [ ] `/v1/chat/completions` streams chunks when `stream: true`
6. [ ] `/v1/embeddings` returns OpenAI-shaped JSON
7. [ ] `/health` returns 200 when backend is reachable
8. [ ] CLI overrides work
9. [ ] LangChain hook constructs a working `ChatOpenAI`
10. [ ] LlamaIndex hook constructs a working `OpenAILike`
