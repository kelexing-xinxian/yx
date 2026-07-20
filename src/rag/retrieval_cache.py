"""In-memory TTL cache for retrieval results."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any


class RetrievalCache:
    """Thread-safe TTL cache keyed by query + strategy + scope."""

    def __init__(self, ttl_seconds: int = 300, enabled: bool = True) -> None:
        self.ttl_seconds = ttl_seconds
        self.enabled = enabled
        self._store: dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _make_key(
        query: str,
        strategy: str,
        top_k: int,
        rerank: bool,
        document_ids: list[str] | None,
    ) -> str:
        payload = {
            "q": query.strip(),
            "s": strategy,
            "k": top_k,
            "r": rerank,
            "d": sorted(document_ids) if document_ids else None,
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(
        self,
        query: str,
        strategy: str,
        top_k: int,
        rerank: bool,
        document_ids: list[str] | None,
    ) -> Any | None:
        if not self.enabled:
            return None
        key = self._make_key(query, strategy, top_k, rerank, document_ids)
        now = time.time()
        with self._lock:
            entry = self._store.get(key)
            if not entry:
                self.misses += 1
                return None
            expires_at, value = entry
            if expires_at <= now:
                del self._store[key]
                self.misses += 1
                return None
            self.hits += 1
            return value

    def set(
        self,
        query: str,
        strategy: str,
        top_k: int,
        rerank: bool,
        document_ids: list[str] | None,
        value: Any,
    ) -> None:
        if not self.enabled:
            return
        key = self._make_key(query, strategy, top_k, rerank, document_ids)
        expires_at = time.time() + self.ttl_seconds
        with self._lock:
            self._store[key] = (expires_at, value)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            hit_rate = round(self.hits / total * 100, 1) if total else 0.0
            return {
                "enabled": self.enabled,
                "entries": len(self._store),
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate_pct": hit_rate,
                "ttl_seconds": self.ttl_seconds,
            }
