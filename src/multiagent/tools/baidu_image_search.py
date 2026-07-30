"""Baidu image search tool for retrieving relevant images from the web."""

from __future__ import annotations

import logging
from typing import Any

import requests

from config.settings import AGENT_WEB_SEARCH_TIMEOUT, BAIDU_API_KEY, BAIDU_SECRET_KEY

from src.multiagent.tools.baidu_search import _get_baidu_access_token

logger = logging.getLogger(__name__)


def baidu_image_search(query: str, num_results: int = 5) -> list[dict[str, str]]:
    """Search for images via Baidu image search API.

    Returns a list of dicts with keys: url, title, source_url.
    Falls back to empty list if API is unavailable.
    """
    query = (query or "").strip()
    if not query:
        return []

    token = _get_baidu_access_token()
    if not token:
        logger.warning("Baidu access token not available for image search")
        return _baidu_image_search_fallback(query, num_results)

    try:
        url = "https://aip.baidubce.com/rest/2.0/imagesearch/v1/combination"
        params = {"access_token": token}
        payload = {
            "query": query,
            "pn": 0,
            "rn": num_results,
        }
        resp = requests.post(
            url, params=params, data=payload, timeout=AGENT_WEB_SEARCH_TIMEOUT
        )
        resp.raise_for_status()
        data = resp.json()
        items = data.get("result", data.get("data", []))

        results: list[dict[str, str]] = []
        for item in items[:num_results]:
            if isinstance(item, dict):
                img_url = item.get("thumb_url", item.get("obj_url", ""))
                if img_url:
                    results.append({
                        "url": img_url,
                        "title": item.get("from_url_title", query),
                        "source_url": item.get("from_url", ""),
                    })
        return results
    except Exception as e:
        logger.warning("Baidu image search failed: %s", e)
        return _baidu_image_search_fallback(query, num_results)


def _baidu_image_search_fallback(query: str, num_results: int) -> list[dict[str, str]]:
    """Fallback: scrape Baidu image search results page."""
    try:
        url = "https://image.baidu.com/search/acjson"
        params = {
            "tn": "resultjson_com",
            "word": query,
            "pn": 0,
            "rn": num_results,
            "ie": "utf-8",
        }
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        }
        resp = requests.get(url, params=params, headers=headers, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        items = data.get("data", [])

        results: list[dict[str, str]] = []
        for item in items[:num_results]:
            if isinstance(item, dict):
                img_url = item.get("thumbURL", item.get("middleURL", item.get("objURL", "")))
                if img_url:
                    results.append({
                        "url": img_url,
                        "title": item.get("fromPageTitle", query),
                        "source_url": item.get("fromURL", ""),
                    })
        return results
    except Exception as e:
        logger.warning("Baidu image search fallback failed: %s", e)
        return []
