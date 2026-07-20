"""Lightweight in-process retrieval telemetry."""

from __future__ import annotations

import threading
import time
from collections import Counter
from typing import Any


class RetrievalTelemetry:
    """Record retrieval events for health panel and debugging."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total_queries = 0
        self.total_latency_ms = 0.0
        self.cache_hits = 0
        self.strategy_counts: Counter[str] = Counter()
        self.last_event: dict[str, Any] | None = None

    def record(
        self,
        *,
        query: str,
        strategy: str,
        routed_from: str | None,
        latency_ms: float,
        result_count: int,
        cache_hit: bool,
        rerank: bool,
    ) -> None:
        with self._lock:
            self.total_queries += 1
            self.total_latency_ms += latency_ms
            if cache_hit:
                self.cache_hits += 1
            self.strategy_counts[strategy] += 1
            self.last_event = {
                "query": query[:80],
                "strategy": strategy,
                "routed_from": routed_from,
                "latency_ms": round(latency_ms, 1),
                "result_count": result_count,
                "cache_hit": cache_hit,
                "rerank": rerank,
                "at": time.strftime("%H:%M:%S"),
            }

    def summary(self) -> dict[str, Any]:
        with self._lock:
            avg_latency = (
                round(self.total_latency_ms / self.total_queries, 1)
                if self.total_queries
                else 0.0
            )
            cache_rate = (
                round(self.cache_hits / self.total_queries * 100, 1)
                if self.total_queries
                else 0.0
            )
            return {
                "total_queries": self.total_queries,
                "avg_latency_ms": avg_latency,
                "cache_hit_rate_pct": cache_rate,
                "strategy_counts": dict(self.strategy_counts),
                "last_event": self.last_event,
            }


# Module-level singleton used by retriever and UI
telemetry = RetrievalTelemetry()
