"""LangChain ChatOpenAI wrapper for DeepSeek (OpenAI-compatible)."""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from config.settings import AGENT_REQUEST_TIMEOUT, DEEPSEEK_API_KEY, DEEPSEEK_API_URL, DEEPSEEK_MODEL


def _openai_compatible_base_url(api_url: str) -> str:
    """Convert full chat-completions URL to ChatOpenAI base_url."""
    url = (api_url or "").rstrip("/")
    for suffix in ("/chat/completions", "/completions"):
        if url.endswith(suffix):
            url = url[: -len(suffix)]
            break
    if not url:
        return "https://api.deepseek.com/v1"
    if url.endswith("/v1"):
        return url
    return f"{url}/v1"


def get_chat_llm(*, temperature: float = 0.0, model: str | None = None) -> ChatOpenAI:
    """Build a ChatOpenAI client pointed at DeepSeek."""
    return ChatOpenAI(
        model=model or DEEPSEEK_MODEL,
        temperature=temperature,
        api_key=DEEPSEEK_API_KEY,
        base_url=_openai_compatible_base_url(DEEPSEEK_API_URL),
        timeout=AGENT_REQUEST_TIMEOUT,
        max_retries=2,
    )
