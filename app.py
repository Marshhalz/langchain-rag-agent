import argparse
import warnings
import gradio as gr

warnings.filterwarnings("ignore", category=DeprecationWarning)

from src import config
from src.vector_store import build_or_load
from src.agent import build


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rebuild-index", action="store_true", help="re-embed the docs folder")
    p.add_argument("--share", action="store_true", help="create a public gradio link")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    print(f"LLM model       : {config.LLM_MODEL}")
    print(f"Embedding model : {config.EMBED_MODEL}")
    print(f"Docs dir        : {config.DOCS_DIR}")
    print(f"Index dir       : {config.INDEX_DIR}")
    print(f"Web search      : {'enabled' if config.SERPAPI_KEY else 'disabled'}")

    store = build_or_load(rebuild=args.rebuild_index)
    agent = build(store)

    def respond(message, _history):
        try:
            return agent.invoke({"input": message}).get("output", "")
        except Exception as e:
            return f"Error: {e}"

    gr.ChatInterface(
        fn=respond,
        chatbot=gr.Chatbot(height=520, type="messages"),
        textbox=gr.Textbox(placeholder="Ask about your indexed docs, the web, or run Python..."),
        title="Conversational RAG Agent",
        description="Local LLM (Ollama) + FAISS retrieval + web search + Python REPL",
        examples=[
            "How do I build a custom agent in LangChain?",
            "Compare FAISS vs Chroma as a vector store",
            "What's 2 to the power of 20?",
            "Who is the current US president?",
        ],
        theme="soft",
    ).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
