"""Example: use the bridge from LangChain as a drop-in replacement for OpenAI.

Requirements:
    pip install langchain-openai
    # And the bridge running on http://localhost:8000
"""
from local_rag_bridge.hooks.langchain import make_chat_model


def main():
    llm = make_chat_model(
        base_url="http://localhost:8000/v1",
        model="llama3",
        temperature=0.7,
    )

    from langchain_core.messages import HumanMessage
    msg = llm.invoke([HumanMessage(content="Say hello in one short sentence.")])
    print("LangChain says:", msg.content)


if __name__ == "__main__":
    main()
