# Conversational RAG Agent

A chat agent that combines retrieval over your own documents, web search,
and a Python REPL — running on a local LLM via Ollama. Built with
LangChain, FAISS, and a Gradio front-end.

## What it does

- **Retrieval** — FAISS vector store over `.md` / `.txt` files in `docs/`,
  embedded with a local Ollama embedding model
- **Web search** — falls back to SerpAPI when the local docs don't have
  the answer (optional; needs an API key)
- **Python REPL** — the agent can run small calculations / scripts
- **Conversational memory** — past turns are kept in the prompt
- **Gradio UI** — chat in the browser

The agent decides which tool to use based on the question. The system
prompt steers it to try the document retriever first and fall back to
web search if the retrieval result is insufficient.

## Setup

### 1. Python environment

```bash
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Ollama

Install [Ollama](https://ollama.com) and pull a chat model + an embedding model:

```bash
ollama pull gemma3:12b           # any chat model — change in .env if you prefer mistral / llama3 / phi4
ollama pull nomic-embed-text     # embeddings
```

### 3. Configuration

```bash
cp .env.example .env
# edit .env — at minimum set OLLAMA_MODEL; add SERPAPI_API_KEY if you want web search
```

### 4. Add some documents

The `docs/` folder ships empty. Either drop your own `.md` / `.txt` files in,
or use the bundled fetcher:

```bash
# preset: pull Ollama's own README + API docs
python scripts/ingest_docs.py --preset ollama

# preset: pull LangChain core docs
python scripts/ingest_docs.py --preset langchain

# custom URLs
python scripts/ingest_docs.py --urls https://example.com/page1.md https://example.com/page2.md

# from a file (one URL per line)
python scripts/ingest_docs.py --file urls.txt
```

## Run

```bash
python app.py
```

Opens `http://localhost:7860`. First run will build the FAISS index from
whatever is in `docs/` — subsequent runs reload it instantly. Force a
rebuild after adding new documents:

```bash
python app.py --rebuild-index
```

## Layout

```
langchain-rag-agent/
├── app.py                  # Gradio entry point
├── src/
│   ├── config.py           # env-driven settings
│   ├── vector_store.py     # FAISS build / load
│   └── agent.py            # LLM + tools + conversational memory
├── scripts/
│   └── ingest_docs.py      # fetch web pages / GitHub raw files into docs/
├── docs/                   # YOUR documents go here (gitignored)
├── faiss_index/            # generated — gitignored
├── .env.example
├── requirements.txt
└── README.md
```

## Configuration reference

All settings read from `.env`:

| Variable | Default | Effect |
|---|---|---|
| `OLLAMA_MODEL` | `gemma3:12b` | Chat model name (must be `ollama pull`-ed first) |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `SERPAPI_API_KEY` | empty | If set, enables the web search tool |
| `DOCS_DIR` | `docs` | Where to look for `.md` / `.txt` files to index |
| `INDEX_DIR` | `faiss_index` | Where the FAISS index is persisted |
| `CHUNK_SIZE` | `1000` | Characters per chunk when splitting documents |
| `CHUNK_OVERLAP` | `100` | Overlap between adjacent chunks |
| `RETRIEVAL_K` | `4` | Top-k chunks pulled per retrieval call |

## How the tool selection works

The agent is a `CHAT_CONVERSATIONAL_REACT_DESCRIPTION` agent — it picks
tools based on each tool's description string. The retriever tool's
description explicitly tells the model to try it first and to **fall back**
to web search if it returns `"No relevant documents found"`. This is
better than naive routing because it lets the LLM make the call based on
what the retriever actually returned.

The Python REPL has a generic "run small Python expressions" description,
so the agent only reaches for it on questions like *"what's 2^20"* or
*"how many seconds in a year"*.

## Limitations

- Web search needs an internet connection and a SerpAPI key (free tier
  covers light personal use)
- FAISS index is in-memory; for collections > a few hundred MB switch to
  Chroma or Qdrant
- No streaming responses — the Gradio interface waits for the full
  answer. Adding streaming would require swapping the agent for an
  `AgentExecutor` with a streaming callback
- No source citations in the UI — the retriever returns raw chunks; if
  you want footnote-style citations, intercept the tool output and
  format it back into the response

## Coursework origin

Built for a Big Data course (Cairo University) — the original notebook
mixed config, vector store, agent, and UI in one file. This repo splits
those out and adds a doc-ingestion CLI.
