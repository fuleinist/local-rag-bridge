#!/usr/bin/env bash
# Examples for hitting the bridge with curl. Assumes the bridge is on :8000
# and Ollama is on :11434.

set -euo pipefail

BRIDGE="${BRIDGE:-http://localhost:8000}"

echo "=== Health ==="
curl -s "$BRIDGE/health" | jq

echo
echo "=== Models ==="
curl -s "$BRIDGE/v1/models" | jq

echo
echo "=== Chat ==="
curl -s "$BRIDGE/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Say hello in one short sentence."}
    ],
    "temperature": 0.7
  }' | jq

echo
echo "=== Streaming Chat ==="
curl -sN "$BRIDGE/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3",
    "messages": [{"role": "user", "content": "Count to 5."}],
    "stream": true
  }'

echo
echo "=== Embeddings ==="
curl -s "$BRIDGE/v1/embeddings" \
  -H "Content-Type: application/json" \
  -d '{
    "input": "Hello world",
    "model": "nomic-embed-text"
  }' | jq '.data[0].embedding | length'
