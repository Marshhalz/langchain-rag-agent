import os
from dotenv import load_dotenv

load_dotenv()

LLM_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:12b")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

DOCS_DIR = os.getenv("DOCS_DIR", "docs")
INDEX_DIR = os.getenv("INDEX_DIR", "faiss_index")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "4"))

SERPAPI_KEY = os.getenv("SERPAPI_API_KEY")
