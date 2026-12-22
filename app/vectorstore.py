from langchain_postgres import PGVector

from .config import get_settings
from .embeddings import collection_name, get_embeddings
from .runtime_config import AIConfig


def get_store(cfg: AIConfig, reset: bool = False) -> PGVector:
    return PGVector(
        embeddings=get_embeddings(cfg),
        collection_name=collection_name(cfg),
        connection=get_settings().sqlalchemy_url,
        use_jsonb=True,
        pre_delete_collection=reset,
    )


def retrieve(cfg: AIConfig, query: str, k: int | None = None) -> list[dict]:
    docs = get_store(cfg).similarity_search_with_score(query, k=k or cfg.top_k)
    return [{"text": d.page_content, "score": round(1 - float(score), 3), **d.metadata} for d, score in docs]
