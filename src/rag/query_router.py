"""Automatic retrieval strategy selection based on query characteristics."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class RouteDecision:
    strategy: str
    reason: str
    confidence: float


_TROUBLE_WORDS = (
    "故障", "无法", "不能", "不工作", "报错", "失败", "异常", "没反应", "打不开", "连不上",
)
_HOWTO_PATTERN = re.compile(r"如何|怎么|怎样|咋|咋样")
_VAGUE_PATTERN = re.compile(r"介绍|说明|是什么|有哪些|有什么|功能|特点|概述")


class QueryRouter:
    """Rule-based query router — no LLM required."""

    VALID_TARGETS = {"standard", "hyde", "rewrite", "multi_query"}

    def route(self, query: str) -> RouteDecision:
        q = query.strip()
        if not q:
            return RouteDecision("standard", "空查询", 1.0)

        char_len = len(q)
        has_question = "?" in q or "？" in q or bool(_HOWTO_PATTERN.search(q))

        if char_len <= 6 and not has_question:
            return RouteDecision("standard", "短关键词，标准向量检索", 0.88)

        if any(w in q for w in _TROUBLE_WORDS) and char_len >= 8:
            return RouteDecision("multi_query", "故障排查，多查询 RRF 扩展", 0.84)

        if _HOWTO_PATTERN.search(q):
            return RouteDecision("standard", "操作类问题，标准检索（低延迟）", 0.86)

        if char_len > 60 or q.count("，") + q.count(",") >= 3:
            return RouteDecision("multi_query", "复杂多子句，RRF 融合", 0.8)

        if char_len <= 14 and _VAGUE_PATTERN.search(q):
            return RouteDecision("standard", "概述类问题，标准检索（低延迟）", 0.78)

        if char_len <= 10 and not has_question:
            return RouteDecision("standard", "简短查询，标准检索", 0.82)

        return RouteDecision("standard", "默认标准向量检索", 0.72)

    def resolve(self, strategy: str, query: str) -> tuple[str, RouteDecision | None]:
        """Return effective strategy; None decision when not auto-routed."""
        if strategy != "auto":
            return strategy, None
        decision = self.route(query)
        return decision.strategy, decision
