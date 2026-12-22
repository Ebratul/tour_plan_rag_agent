"""AI settings edited from the admin panel, fetched from the backend and cached."""
import os
import time
from dataclasses import dataclass

from . import backend_client
from .config import get_settings


@dataclass(frozen=True)
class AIConfig:
    enabled: bool
    base_url: str
    api_key: str
    chat_model: str
    temperature: float
    max_output_tokens: int
    max_input_chars: int
    history_messages: int
    system_prompt: str
    embedding_provider: str
    embedding_base_url: str
    embedding_api_key: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    langsmith_tracing: bool
    langsmith_api_key: str
    langsmith_project: str


_cache: tuple[float, AIConfig] | None = None


def _to_config(v: dict) -> AIConfig:
    return AIConfig(
        enabled=bool(v.get("ai_enabled", True)),
        base_url=str(v.get("ai_base_url", "https://openrouter.ai/api/v1")),
        api_key=str(v.get("ai_api_key", "")),
        chat_model=str(v.get("ai_chat_model", "")),
        temperature=float(v.get("ai_temperature", 0.3)),
        max_output_tokens=int(v.get("ai_max_output_tokens", 1024)),
        max_input_chars=int(v.get("ai_max_input_chars", 4000)),
        history_messages=int(v.get("ai_history_messages", 10)),
        system_prompt=str(v.get("ai_system_prompt", "")),
        embedding_provider=str(v.get("embedding_provider", "local")),
        embedding_base_url=str(v.get("embedding_base_url", "")),
        embedding_api_key=str(v.get("embedding_api_key", "")),
        embedding_model=str(v.get("embedding_model", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")),
        chunk_size=int(v.get("rag_chunk_size", 800)),
        chunk_overlap=int(v.get("rag_chunk_overlap", 120)),
        top_k=int(v.get("rag_top_k", 4)),
        langsmith_tracing=bool(v.get("langsmith_tracing", False)),
        langsmith_api_key=str(v.get("langsmith_api_key", "")),
        langsmith_project=str(v.get("langsmith_project", "tourplan-rag")),
    )


def _apply_langsmith(cfg: AIConfig) -> None:
    """LangSmith is configured through env vars that LangChain reads at call time."""
    on = cfg.langsmith_tracing and bool(cfg.langsmith_api_key)
    os.environ["LANGSMITH_TRACING"] = "true" if on else "false"
    if on:
        os.environ["LANGSMITH_API_KEY"] = cfg.langsmith_api_key
        os.environ["LANGSMITH_PROJECT"] = cfg.langsmith_project


def get_config(force: bool = False) -> AIConfig:
    global _cache
    ttl = get_settings().config_ttl_seconds
    if not force and _cache and time.time() - _cache[0] < ttl:
        return _cache[1]
    cfg = _to_config(backend_client.get("/internal/ai-config")["data"])
    _apply_langsmith(cfg)
    _cache = (time.time(), cfg)
    return cfg
