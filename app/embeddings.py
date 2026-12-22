"""Embedding model chosen from admin settings: local fastembed (free) or any OpenAI compatible API."""
import re
from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from .runtime_config import AIConfig


class FastEmbedEmbeddings(Embeddings):
    """Runs on CPU, no API key. Multilingual models handle Bangla."""

    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name, cache_dir="local_cache/fastembed")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.embed([text]))).tolist()


@lru_cache(maxsize=4)
def _local(model: str) -> Embeddings:
    return FastEmbedEmbeddings(model)


def get_embeddings(cfg: AIConfig) -> Embeddings:
    if cfg.embedding_provider == "openai_compatible":
        if not cfg.embedding_api_key:
            raise ValueError("Embedding API key is empty. Set it in Admin > Settings > Embedding.")
        return OpenAIEmbeddings(model=cfg.embedding_model, base_url=cfg.embedding_base_url, api_key=cfg.embedding_api_key, check_embedding_ctx_length=False)
    return _local(cfg.embedding_model)


def collection_name(cfg: AIConfig) -> str:
    """One collection per embedding model, so changing the model never mixes vector sizes."""
    slug = re.sub(r"[^a-z0-9]+", "_", f"{cfg.embedding_provider}_{cfg.embedding_model}".lower()).strip("_")
    return f"tourplan_{slug}"[:60]
