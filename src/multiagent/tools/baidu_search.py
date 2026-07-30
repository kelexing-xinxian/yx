"""Baidu web search tool via Baidu AI Cloud API.

Replaces DuckDuckGo for better domestic (China) access reliability.
Falls back to DuckDuckGo when Baidu API is not configured or fails.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import requests

from config.settings import (
    AGENT_WEB_SEARCH_TIMEOUT,
    BAIDU_API_KEY,
    BAIDU_SECRET_KEY,
    BAIDU_SEARCH_API_URL,
)

logger = logging.getLogger(__name__)

# Baidu access token cache
_baidu_token_cache: dict[str, Any] = {"token": "", "expires_at": 0.0}


def _get_baidu_access_token() -> str:
    """Obtain Baidu access token via API Key + Secret Key."""
    if not BAIDU_API_KEY or not BAIDU_SECRET_KEY:
        return ""

    cached = _baidu_token_cache
    if cached["token"] and time.time() < cached["expires_at"]:
        return cached["token"]

    url = "https://aip.baidubce.com/oauth/2.0/token"
    params = {
        "grant_type": "client_credentials",
        "client_id": BAIDU_API_KEY,
        "client_secret": BAIDU_SECRET_KEY,
    }
    try:
        resp = requests.post(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        token = data.get("access_token", "")
        expires_in = data.get("expires_in", 2592000)
        if token:
            _baidu_token_cache["token"] = token
            _baidu_token_cache["expires_at"] = time.time() + expires_in - 300
            return token
    except Exception as e:
        logger.warning("Failed to get Baidu access token: %s", e)
    return ""


def baidu_web_search(query: str, num_results: int = 5) -> str:
    """Search the web via Baidu AI Cloud API.

    Falls back to DuckDuckGo if Baidu API is unavailable.
    Returns formatted search results string.
    """
    query = (query or "").strip()
    if not query:
        return "请提供有效的搜索关键词。"

    # Try Baidu search first
    token = _get_baidu_access_token()
    if token:
        try:
            url = f"{BAIDU_SEARCH_API_URL}?access_token={token}"
            payload = {
                "query": query,
                "num": num_results,
            }
            resp = requests.post(url, json=payload, timeout=AGENT_WEB_SEARCH_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            results = data.get("result", data.get("results", []))

            if results:
                lines = ["百度搜索结果：\n"]
                for i, item in enumerate(results, 1):
                    if isinstance(item, dict):
                        title = item.get("title", "")
                        snippet = item.get("snippet", item.get("abstract", ""))
                        url_link = item.get("url", item.get("link", ""))
                        lines.append(f"{i}. {title}\n   {snippet}\n   来源: {url_link}")
                    elif isinstance(item, str):
                        lines.append(f"{i}. {item}")
                return "\n".join(lines)
        except Exception as e:
            logger.warning("Baidu search failed, falling back to DuckDuckGo: %s", e)

    # Fallback to DuckDuckGo
    return _duckduckgo_fallback(query)


def _duckduckgo_fallback(query: str) -> str:
    """Fallback to existing DuckDuckGo search."""
    try:
        from src.assistant.tools import _run_duckduckgo_search

        return _run_duckduckgo_search(query)
    except Exception as e:
        logger.error("DuckDuckGo fallback also failed: %s", e)
        return f"联网搜索暂时不可用：{e}。请优先使用知识库检索结果回答。"
