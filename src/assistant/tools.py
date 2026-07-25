"""LangChain tools for the hardware assistant (RAG + web search + utilities)."""

from __future__ import annotations

import datetime
import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any, Callable

from config.settings import AGENT_WEB_SEARCH_TIMEOUT
from langchain_core.tools import StructuredTool, tool

logger = logging.getLogger(__name__)


def _run_duckduckgo_search(query: str, *, timeout: int | None = None) -> str:
    """Web search with multiple backends and graceful fallback.

    Uses duckduckgo_search.DDGS directly (same spirit as Codes tutorial's
    DuckDuckGoSearchRun) for better control over timeouts and backends.
    """
    query = (query or "").strip()
    if not query:
        return "请提供有效的搜索关键词。"

    limit = timeout if timeout is not None else AGENT_WEB_SEARCH_TIMEOUT

    def _search() -> str:
        errors: list[str] = []

        try:
            from duckduckgo_search import DDGS

            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=5))
            if results:
                lines = []
                for i, item in enumerate(results, 1):
                    title = item.get("title") or ""
                    body = item.get("body") or item.get("snippet") or ""
                    href = item.get("href") or item.get("link") or ""
                    lines.append(f"{i}. {title}\n   {body}\n   来源: {href}")
                return "联网搜索结果：\n" + "\n".join(lines)
            errors.append("DDGS 返回空结果")
        except Exception as exc:
            errors.append(f"DDGS: {exc}")
            logger.warning("DDGS search failed: %s", exc)

        try:
            from langchain_community.tools import DuckDuckGoSearchRun

            text = DuckDuckGoSearchRun().invoke(query)
            if text and str(text).strip():
                return f"联网搜索结果：\n{text}"
            errors.append("LangChain DuckDuckGo 返回空结果")
        except Exception as exc:
            errors.append(f"LangChain DDG: {exc}")
            logger.warning("LangChain DuckDuckGo search failed: %s", exc)

        detail = "；".join(errors) if errors else "未知原因"
        return (
            f"联网搜索暂时不可用（{detail}）。"
            "请优先使用知识库检索结果回答，或提示用户稍后再试。"
        )

    if limit <= 0:
        return _search()

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_search)
        try:
            return future.result(timeout=limit)
        except FuturesTimeoutError:
            logger.warning("Web search timed out after %ss for: %s", limit, query[:80])
            return f"联网搜索超时（>{limit}s），请优先基于知识库内容回答。"


def get_web_search_tool() -> StructuredTool:
    """Return a resilient web search tool."""
    return StructuredTool.from_function(
        func=_run_duckduckgo_search,
        name="web_search",
        description=(
            "联网搜索互联网公开信息。适用于：知识库没有覆盖的内容、"
            "产品最新固件/促销/新闻、通用技术概念、对比竞品等。"
            "输入应为简洁的中文或英文搜索关键词。"
        ),
    )


@tool
def get_current_datetime(format_type: str = "full") -> str:
    """获取当前日期和时间。当用户询问现在几点、今天日期时使用。
    format_type: 'full' 完整格式, 'date' 仅日期, 'time' 仅时间。
    """
    now = datetime.datetime.now()
    weekday = "一二三四五六日"[now.weekday()]
    formats = {
        "full": f"{now.strftime('%Y年%m月%d日 %H:%M:%S')} 星期{weekday}",
        "date": f"{now.strftime('%Y年%m月%d日')} 星期{weekday}",
        "time": now.strftime("%H:%M:%S"),
    }
    return formats.get(format_type, formats["full"])


@tool
def calculator(expression: str) -> str:
    """用于数学计算。输入数学表达式（如 2**10 * 3.14），返回计算结果。"""
    try:
        import numexpr

        return str(numexpr.evaluate(expression))
    except Exception as e:
        return f"计算错误: {e}"


def build_knowledge_search_tool(
    search_fn: Callable[[str], tuple[str, list[dict[str, Any]]]],
) -> StructuredTool:
    """Build a RAG knowledge-base tool bound to the current retrieval context."""

    def _search(query: str) -> str:
        context, chunks = search_fn(query)
        if not chunks:
            return "知识库中未找到相关内容。可尝试换用关键词，或改用 web_search 联网补充。"
        lines = [f"共检索到 {len(chunks)} 条相关片段：\n", context]
        return "\n".join(lines)

    return StructuredTool.from_function(
        func=_search,
        name="search_knowledge_base",
        description=(
            "检索科大讯飞硬件产品说明书知识库（智能办公本、蓝牙耳机等）。"
            "优先用于产品功能、操作步骤、规格参数、故障排查等说明书相关问题。"
            "输入应为用户问题或改写后的检索关键词。"
        ),
    )


def build_hardware_tools(
    search_fn: Callable[[str], tuple[str, list[dict[str, Any]]]],
) -> list:
    """Assemble the full toolset for hardware agents."""
    return [
        build_knowledge_search_tool(search_fn),
        get_web_search_tool(),
        get_current_datetime,
        calculator,
    ]
