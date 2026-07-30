"""DeepSeek LLM client (OpenAI-compatible chat completions API).

新增能力（方案阶段G2）：
- chat_json: 强结构化输出，带3次JSON解析重试 + regex 抽取兜底
- describe_image: 多模态VL图片描述（决策点6：OCR双引擎的DeepSeek-VL路径）
"""

from __future__ import annotations

import base64
import json
import logging
import re
from pathlib import Path
from typing import Any, Iterator

import requests

from config.settings import (
    AGENT_REQUEST_TIMEOUT,
    DEEPSEEK_API_KEY,
    DEEPSEEK_API_URL,
    DEEPSEEK_MODEL,
    DEEPSEEK_TEMPERATURE,
    DEEPSEEK_VL_MODEL,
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
                    chunk = json.loads(data)
                    delta = chunk.get("choices", [{}])[0].get("delta", {})
                    token = delta.get("content", "")
                    if token:
                        yield token
                except Exception:
                    continue

    # ---- 新增：结构化JSON输出（方案G2） ----
    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int = 2048,
        schema: dict[str, Any] | None = None,
        max_retries: int = 3,
    ) -> dict[str, Any]:
        """强结构化JSON输出，带重试和regex兜底。

        Args:
            messages: 对话消息（system中请明确要求输出JSON，不含Markdown代码块）
            schema: 可选的JSON schema提示，仅用于system提示强化
            max_retries: 最多重试次数
        """
        # 在首条system消息末尾追加JSON输出约束
        system_boost = ""
        if schema:
            try:
                system_boost = (
                    "\n\n【强约束】你必须严格输出一个合法JSON对象，键名需贴合如下Schema的顶层字段："
                    + json.dumps(schema, ensure_ascii=False)
                    + "\n不要输出Markdown```代码块、不要写任何解释文字、不要输出任何JSON之外的内容。"
                )
            except Exception:
                pass
        else:
            system_boost = (
                "\n\n【强约束】你必须严格输出一个合法JSON对象，不要输出Markdown```代码块、"
                "不要写任何解释文字、不要输出任何JSON之外的内容。"
            )

        final_messages = list(messages)
        if final_messages and final_messages[0].get("role") == "system":
            final_messages[0] = {
                "role": "system",
                "content": final_messages[0].get("content", "") + system_boost,
            }
        else:
            final_messages.insert(0, {"role": "system", "content": system_boost.strip()})

        last_err: Exception | None = None
        last_raw = ""
        for attempt in range(1, max_retries + 1):
            try:
                raw = self.chat(final_messages, temperature=temperature, max_tokens=max_tokens)
                last_raw = raw
                parsed = self._parse_json_lenient(raw)
                if isinstance(parsed, dict):
                    return parsed
                # 第一次失败后，明确要求"只输出JSON"重试
                final_messages.append({"role": "assistant", "content": raw[:1000]})
                final_messages.append({
                    "role": "user",
                    "content": (
                        f"上面的输出不是合法JSON对象。请重新输出，"
                        f"仅输出JSON，不要有任何其它文字。错误：{str(last_err)[:200]}"
                    ),
                })
            except Exception as e:
                last_err = e
                if attempt == max_retries:
                    break
                final_messages.append({
                    "role": "user",
                    "content": f"请重新输出JSON。错误：{str(e)[:200]}",
                })

        # regex 兜底：从最后一次输出里抽取 {...}
        try:
            fallback = self._extract_json_object(last_raw)
            if fallback:
                return fallback
        except Exception as e:
            logger.warning("JSON regex fallback also failed: %s", e)

        raise DeepSeekError(
            f"chat_json failed after {max_retries} retries: {last_err}; "
            f"last raw[:300]={last_raw[:300]!r}"
        )

    @staticmethod
    def _parse_json_lenient(raw: str) -> Any:
        if not raw:
            return None
        # 1) 直接 parse
        try:
            return json.loads(raw)
        except Exception:
            pass
        # 2) 去掉 markdown code fence
        s = raw.strip()
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
        try:
            return json.loads(s)
        except Exception:
            pass
        # 3) 抽取第一个 { ... } 并尝试
        obj = DeepSeekClient._extract_json_object(s)
        if obj is not None:
            return obj
        raise ValueError("No valid JSON found in output")

    @staticmethod
    def _extract_json_object(text: str) -> dict | None:
        if not text:
            return None
        # 找到第一个 '{' 和最后一个 '}'
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end < 0 or end <= start:
            return None
        candidate = text[start : end + 1]
        try:
            return json.loads(candidate)
        except Exception:
            # 渐进式缩减尾括号
            for i in range(end - 1, start, -1):
                if text[i] == "}":
                    try:
                        return json.loads(text[start : i + 1])
                    except Exception:
                        continue
        return None

    # ---- 新增：多模态图片描述（决策点6：DeepSeek-LLM伪VL，OCR双引擎+LLM整理描述） ----
    def describe_image(
        self,
        image_path: str,
        question: str = "请详细描述这张图片的内容，包括其中的产品、界面、文字、品牌、型号、颜色、接口等所有可见特征。",
        *,
        model: str | None = None,
        max_tokens: int = 1024,
    ) -> str:
        """调用「OCR文字+LLM整理」生成图片视觉描述（替代 DeepSeek-VL 模型，避免400错误）。

        原理：先用百度OCR/pytesseract提取图片文字，再用DeepSeek-LLM组织成「视觉描述」。
        失败时返回空字符串，调用方可继续使用标题匹配等兜底。
        """
        from src.multiagent.tools.ocr_tool import image_describe as _ocr_image_describe

        try:
            return _ocr_image_describe(image_path, question=question) or ""
        except Exception as e:
            logger.warning("DeepSeek describe_image via OCR+LLM fallback failed: %s", e)
            return ""


# ── 模块级单例 ──────────────────────────────────────────────────────────────
_INSTANCE: DeepSeekClient | None = None


def get_deepseek_client() -> DeepSeekClient:
    """获取/创建全局 DeepSeekClient 单例（供 vision_agent / content_agent / ocr_tool 使用）。

    当未配置 API Key 时仍返回实例，仅在实际调用时抛出 DeepSeekError。
    """
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = DeepSeekClient()
    return _INSTANCE

