"""Rebuild the knowledge index from backend content and admin knowledge documents."""
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import backend_client
from .runtime_config import get_config
from .vectorstore import get_store


def rebuild_index() -> dict:
    cfg = get_config(force=True)
    sources = backend_client.get("/internal/knowledge")["data"]
    splitter = RecursiveCharacterTextSplitter(chunk_size=cfg.chunk_size, chunk_overlap=min(cfg.chunk_overlap, cfg.chunk_size // 2))
    docs: list[Document] = []
    for src in sources:
        meta = {"source_id": src["id"], "type": src["type"], "title": src["title"], "href": src.get("href") or ""}
        for i, chunk in enumerate(splitter.split_text(src["text"])):
            docs.append(Document(page_content=chunk, metadata={**meta, "chunk": i}))
    store = get_store(cfg, reset=True)
    if docs:
        store.add_documents(docs, ids=[f"{d.metadata['source_id']}:{d.metadata['chunk']}" for d in docs])
    return {"documents": len(sources), "chunks": len(docs), "embedding_model": cfg.embedding_model, "chunk_size": cfg.chunk_size}
