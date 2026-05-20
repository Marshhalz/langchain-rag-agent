import os
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

from . import config


def _load_docs(docs_dir):
    docs = []

    for pattern in ("**/*.md", "**/*.txt"):
        try:
            loader = DirectoryLoader(
                docs_dir,
                glob=pattern,
                loader_cls=TextLoader,
                loader_kwargs={"encoding": "utf-8"},
                recursive=True,
                silent_errors=True,
            )
            docs.extend(loader.load())
        except Exception as e:
            print(f"warn: {pattern} loader failed: {e}")

    return docs


def build_or_load(docs_dir=None, index_dir=None, rebuild=False):
    docs_dir = docs_dir or config.DOCS_DIR
    index_dir = index_dir or config.INDEX_DIR

    embeddings = OllamaEmbeddings(model=config.EMBED_MODEL)

    if os.path.exists(index_dir) and not rebuild:
        print(f"loading FAISS index from {index_dir}")
        return FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)

    docs = _load_docs(docs_dir)
    if not docs:
        print(f"warn: no .md/.txt files found in {docs_dir} — building empty index")
        docs = [Document(page_content="No documents indexed yet.")]
    else:
        print(f"loaded {len(docs)} files from {docs_dir}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)
    print(f"split into {len(chunks)} chunks")

    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(index_dir)
    print(f"saved index to {index_dir}")
    return store
