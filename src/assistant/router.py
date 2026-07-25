"""Smart routing: fast RAG vs KB + web supplement vs full agent."""

from __future__ import annotations

import re

from config.settings import (
    AGENT_FAST_SCORE_THRESHOLD,
    AGENT_FAST_STRONG_THRESHOLD,
    AGENT_KB_SUFFICIENT_THRESHOLD,
)

_WEB_HINTS = re.compile(
    r"最新|固件|更新|新闻|对比|竞品|价格|促销|上市|发布|怎么样|评价|推荐|哪个好|区别|"
    r"其他产品|有哪些|还有什么|产品线|官网|商城|购买|查一下|查看|了解|介绍|"
    r"学习机|录音笔|翻译机|词典笔|耳机|手表|平板|电视|音箱|摄像头",
    re.I,
)

_FILLER = re.compile(
    r"帮我|请|能否|可以|想要|麻烦|查询|查一查|看看|告诉我|介绍一下|说说",
)

_PRODUCT_TERMS = (
    "学习机", "录音笔", "翻译机", "词典笔", "智能办公本", "办公本", "蓝牙耳机",
    "耳机", "Air2", "Air3", "X5", "X5 Pro", "手表", "平板", "电视", "音箱",
)


def needs_web_search(question: str) -> bool:
    """Heuristic: question likely needs internet beyond the manual KB."""
    return bool(_WEB_HINTS.search(question or ""))


def _extract_query_terms(question: str) -> list[str]:
    q = _FILLER.sub(" ", question or "")
    terms: list[str] = []
    seen: set[str] = set()
    for part in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9][\w.\-]*", q):
        token = part.strip()
        if len(token) < 2 or token in seen:
            continue
        seen.add(token)
        terms.append(token)
    return terms[:10]


def _chunk_text(chunk: dict) -> str:
    return " ".join(
        str(chunk.get(key) or "")
        for key in ("content", "document_id", "heading_path", "heading", "source")
    )


def is_kb_sufficient(
    question: str,
    chunks: list[dict],
    *,
    threshold: float | None = None,
) -> bool:
    """True when retrieved chunks are relevant enough to answer without web."""
    if not chunks:
        return False

    min_score = threshold if threshold is not None else AGENT_KB_SUFFICIENT_THRESHOLD
    top = chunks[0]
    score = float(top.get("relevance_score", top.get("score", 0)) or 0)
    if score < min_score:
        return False

    content = _chunk_text(top)
    terms = _extract_query_terms(question)
    if not terms:
        return True

    hits = sum(1 for term in terms if term in content)
    if hits == 0:
        return False

    for product in _PRODUCT_TERMS:
        if product in question and product not in content:
            return False

    if len(terms) >= 2 and hits < max(1, len(terms) // 2):
        return False

    return True


def should_supplement_with_web(
    question: str,
    chunks: list[dict],
    *,
    enable_web: bool,
) -> bool:
    """Use web search when KB is empty, weak, or the question needs open-web info."""
    if not enable_web:
        return False
    if not chunks:
        return True
    if not is_kb_sufficient(question, chunks):
        return True
    if needs_web_search(question):
        return True
    return False


def should_use_fast_rag(
    question: str,
    chunks: list[dict],
    *,
    enable_web: bool,
    threshold: float | None = None,
) -> bool:
    """Use single-shot KB-only RAG only when hits are strong and truly on-topic."""
    if not chunks or not is_kb_sufficient(question, chunks):
        return False

    min_score = threshold if threshold is not None else AGENT_FAST_SCORE_THRESHOLD
    top = chunks[0]
    score = float(top.get("relevance_score", top.get("score", 0)) or 0)
    if score >= AGENT_FAST_STRONG_THRESHOLD:
        return True
    if enable_web and needs_web_search(question):
        return False
    return score >= min_score
