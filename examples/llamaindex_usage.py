"""Example: use the bridge from LlamaIndex as a drop-in replacement for OpenAI.

Requirements:
    pip install llama-index llama-index-llms-openai-like
    # And the bridge running on http://localhost:8000
"""
from local_rag_bridge.hooks.llamaindex import make_llm


def main():
    llm = make_llm(
        base_url="http://localhost:8000/v1",
        model="llama3",
        temperature=0.7,
    )

    resp = llm.complete("Say hello in one short sentence.")
    print("LlamaIndex says:", resp.text)


if __name__ == "__main__":
    main()
