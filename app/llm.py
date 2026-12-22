from langchain_openai import ChatOpenAI

from .config import get_settings
from .runtime_config import AIConfig


class NotConfigured(RuntimeError):
    pass


def get_chat_model(cfg: AIConfig) -> ChatOpenAI:
    """Any OpenAI compatible endpoint: OpenRouter (default), Groq, Together, local Ollama, OpenAI."""
    if not cfg.api_key and "localhost" not in cfg.base_url:
        raise NotConfigured("The assistant has no API key yet. An admin can add it in Admin > Settings > AI.")
    if not cfg.chat_model:
        raise NotConfigured("No chat model is selected. An admin can set it in Admin > Settings > AI.")
    return ChatOpenAI(
        model=cfg.chat_model,
        base_url=cfg.base_url,
        api_key=cfg.api_key or "not-needed",
        temperature=cfg.temperature,
        max_completion_tokens=cfg.max_output_tokens,
        timeout=60,
        max_retries=1,
        # OpenRouter uses these for attribution; other providers ignore them
        default_headers={"HTTP-Referer": get_settings().frontend_url, "X-Title": "TourPlan BD"},
    )
