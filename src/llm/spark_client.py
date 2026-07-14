"""Xunfei Spark (讯飞星火) LLM client via HTTP OpenAPI."""

from __future__ import annotations

import logging
from typing import Any

import requests

from config.settings import SPARK_API_KEY, SPARK_API_URL, SPARK_MODEL, SPARK_TEMPERATURE

logger = logging.getLogger(__name__)


class SparkError(Exception):
    """Raised when Spark API calls fail."""


class SparkClient:
    """Client for Xunfei Spark chat completions API (OpenAI-compatible)."""

    def __init__(
        self,
        api_key: str | None = None,
        api_url: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
    ) -> None:
        self.api_key = api_key or SPARK_API_KEY
        self.api_url = api_url or SPARK_API_URL
        self.model = model or SPARK_MODEL
        self.temperature = temperature if temperature is not None else SPARK_TEMPERATURE

        if not self.api_key:
            raise SparkError("SPARK_API_KEY is not set. Configure it in .env")

    @property
    def _headers(self) -> dict[str, str]:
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
        """Send chat messages and return assistant reply text."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }

        logger.info("Calling Spark API model=%s", self.model)
        response = requests.post(
            self.api_url,
            headers=self._headers,
            json=payload,
            timeout=120,
        )
        response.raise_for_status()
        body = response.json()

        if "error" in body:
            err = body["error"]
            raise SparkError(f"Spark API error: {err.get('message', err)}")

        choices = body.get("choices", [])
        if not choices:
            raise SparkError(f"No choices in Spark response: {body}")

        message = choices[0].get("message", {})
        content = message.get("content", "")
        if not content:
            raise SparkError(f"Empty content in Spark response: {body}")

        return content.strip()

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int = 2048,
    ):
        """Stream chat completion tokens (generator)."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        response = requests.post(
            self.api_url,
            headers=self._headers,
            json=payload,
            timeout=120,
            stream=True,
        )
        response.raise_for_status()

        import json

        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    yield content
            except json.JSONDecodeError:
                continue
