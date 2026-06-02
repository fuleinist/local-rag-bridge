"""Example: use the bridge with raw HTTP via httpx (no framework needed)."""
import asyncio
import httpx


async def main():
    base = "http://localhost:8000"

    async with httpx.AsyncClient(timeout=60.0) as client:
        # Chat
        r = await client.post(
            f"{base}/v1/chat/completions",
            json={
                "model": "llama3",
                "messages": [{"role": "user", "content": "Hello!"}],
            },
        )
        print("Chat:", r.json()["choices"][0]["message"]["content"])

        # Embeddings
        r = await client.post(
            f"{base}/v1/embeddings",
            json={"input": ["Hello", "World"], "model": "nomic-embed-text"},
        )
        data = r.json()
        print(f"Embeddings: {len(data['data'])} vectors of dim {len(data['data'][0]['embedding'])}")


if __name__ == "__main__":
    asyncio.run(main())
