"""DeepSeek LLM client (OpenAI-compatible chat completions API)."""

from __future__ import annotations

import logging
from typing import Any, Iterator

import requests

from config.settings import (
    AGENT_REQUEST_TIMEOUT,
    DEEPSEEK_API_KEY,
    DEEPSEEK_API_URL,
    DEEPSEEK_MODEL,
    DEEPSEEK_TEMPERATURE,
)

logger = logging.getLogger(__name__)


class DeepSeekError(Exception):
    """Raised when DeepSeek API calls fail."""


class DeepSeekClient:
    """Client for DeepSeek chat completions API."""

    def __init__(
        self,
        api_key: str | None = None,
        api_url: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
    ) -> None:
        self.api_key = api_key or DEEPSEEK_API_KEY
        self.api_url = api_url or DEEPSEEK_API_URL
        self.model = model or DEEPSEEK_MODEL
        self.temperature = temperature if temperature is not None else DEEPSEEK_TEMPERATURE

    @staticmethod
    def is_configured() -> bool:
        return bool(DEEPSEEK_API_KEY.strip())

    @property
    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise DeepSeekError("DEEPSEEK_API_KEY 未配置，请在 .env 中设置")
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int = 2048,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }

        logger.info("Calling DeepSeek API model=%s", self.model)
        response = requests.post(
            self.api_url,
            headers=self._headers,
            json=payload,
            timeout=AGENT_REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        body = response.json()

        if "error" in body:
            err = body["error"]
            raise DeepSeekError(f"DeepSeek API error: {err.get('message', err)}")

        choices = body.get("choices", [])
        if not choices:
            raise DeepSeekError(f"No choices in DeepSeek response: {body}")

        content = choices[0].get("message", {}).get("content", "")
        if not content:
            raise DeepSeekError("Empty content in DeepSeek response")
        return content

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int = 2048,
    ) -> Iterator[str]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        with requests.post(
            self.api_url,
            headers=self._headers,
            json=payload,
            timeout=AGENT_REQUEST_TIMEOUT,
            stream=True,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    break
                try:
                    import json
                    chunk = json.loads(data)
                    delta = chunk.get("choices", [{}])[0].get("delta", {})
                    token = delta.get("content", "")
                    if token:
                        yield token
                except Exception:
                    continue
