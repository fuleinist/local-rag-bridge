# Local RAG Bridge

Unified API layer connecting **local LLMs** (Ollama, llama.cpp, vLLM) to existing RAG pipelines with **plug-and-play embedding support**.

Drop-in replacement for the OpenAI API surface (`/v1/chat/completions`, `/v1/embeddings`, `/v1/models`) that routes to whatever you have running locally. Existing LangChain / LlamaIndex code keeps working — just point it at `http://localhost:8000/v1` instead of `api.openai.com`.

## Why

Local AI is trending but RAG pipelines are complex to set up. LangChain and LlamaIndex default to OpenAI's API; switching to a local model means rewriting embedding and LLM calls. Local RAG Bridge sits in the middle: it speaks the OpenAI wire format on one side, and Ollama / llama.cpp / vLLM HTTP APIs on the other.

## Quick Start

```bash
pip install -e ".[ollama,sentence]"

# Start the bridge (defaults to localhost:11434 for Ollama)
lrb serve

# In another terminal — same shape as the OpenAI SDK
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "llama3", "messages": [{"role": "user", "content": "Hello!"}]}'

curl http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello world", "model": "nomic-embed-text"}'

curl http://localhost:8000/v1/models
```

Filter by model type (mirrors `lrb models --llm` / `--embed`):
```bash
curl http://localhost:8000/v1/models?type=llm     # only LLM backend models
curl http://localhost:8000/v1/models?type=embed   # only embedding provider models
```

## LangChain / LlamaIndex

```python
# LangChain — point the OpenAI wrapper at the bridge
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed",
    model="llama3",
)

# LlamaIndex
from llama_index.llms.openai_like import OpenAILike
llm = OpenAILike(
    api_base="http://localhost:8000/v1",
    api_key="not-needed",
    model="llama3",
)
```

## Configuration

`config.yaml`:
```yaml
server:
  host: "0.0.0.0"
  port: 8000

llm:
  backend: ollama           # ollama | llamacpp | vllm
  base_url: http://localhost:11434
  default_model: llama3

embedding:
  backend: ollama           # ollama | sentence | fastembed
  base_url: http://localhost:11434
  default_model: nomic-embed-text
```

CLI flags override the file:
```bash
lrb serve --port 9000 --llm-backend vllm --llm-base-url http://gpu-host:8001
```

## Architecture

```
src/local_rag_bridge/
  main.py             — FastAPI app, lifespan, router wiring
  cli.py              — click CLI: serve, config, models
  config.py           — pydantic-settings, YAML+env loading
  backends/
    base.py           — LLMBackend abstract class
    ollama.py         — Ollama HTTP client
    llamacpp.py       — llama.cpp server client
    vllm.py           — vLLM HTTP client
  embeddings/
    base.py           — EmbeddingProvider abstract class
    ollama.py         — Ollama embedding proxy
    sentence.py       — sentence-transformers
    fastembed.py      — fastembed
  routers/
    chat.py           — /v1/chat/completions
    embeddings.py     — /v1/embeddings
    models.py         — /v1/models
    health.py         — /health
  hooks/
    langchain.py      — LangChain compatibility helpers
    llamaindex.py     — LlamaIndex compatibility helpers
```

## License

MIT
