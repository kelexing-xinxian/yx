"""RAG retriever: vector search + context building + advanced retrieval."""

from __future__ import annotations

import logging
import time
from typing import Any

from config.settings import (
    RERANK_CANDIDATE_MULTIPLIER,
    RERANK_MIN_SCORE,
    RERANK_POOL_MAX,
    RERANK_SCORE_ALPHA,
    RETRIEVAL_CACHE_ENABLED,
    RETRIEVAL_CACHE_TTL,
)
from src.embedding.bge_embedder import BGEEmbedder
from src.observability.telemetry import telemetry
from src.rag.advanced_retrieval import (
    apply_relevance_scores,
    filter_by_relevance_threshold,
    hyde_retrieve,
    multi_query_retrieve,
    rerank_candidates,
    rewrite_query,
)
from src.rag.query_router import QueryRouter
from src.rag.retrieval_cache import RetrievalCache
from src.vector_store.milvus_store import MilvusStore

logger = logging.getLogger(__name__)

_strategy_cache = RetrievalCache(ttl_seconds=RETRIEVAL_CACHE_TTL, enabled=RETRIEVAL_CACHE_ENABLED)
_router = QueryRouter()


class RAGRetriever:
    """Retrieve relevant document chunks and build LLM context.

    Supports 5 retrieval strategies:
    - auto:           QueryRouter automatic selection
    - standard:       Direct vector search (default)
    - hyde:           Hypothetical Document Embeddings
    - rewrite:        Query rewriting before search
    - multi_query:    Multi-query expansion with RRF fusion
    All strategies support optional re-ranking of candidates.
    """

    VALID_STRATEGIES = {"auto", "standard", "hyde", "rewrite", "multi_query"}

    @staticmethod
    def _retrieval_top_k(top_k: int, rerank: bool) -> int:
        """Expand candidate pool before re-ranking for better recall."""
        if not rerank:
            return top_k
        return min(max(top_k * RERANK_CANDIDATE_MULTIPLIER, top_k + 3), RERANK_POOL_MAX)

    def __init__(
        self,
        embedder: BGEEmbedder | None = None,
        store: MilvusStore | None = None,
        cache: RetrievalCache | None = None,
        router: QueryRouter | None = None,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._cache = cache or _strategy_cache
        self._router = router or _router
        self._last_rerank_meta: dict[str, Any] = {}
        self._last_route: dict[str, Any] | None = None

    @property
    def embedder(self) -> BGEEmbedder:
        if self._embedder is None:
            self._embedder = BGEEmbedder()
        return self._embedder

    @property
    def store(self) -> MilvusStore:
        if self._store is None:
            self._store = MilvusStore()
        return self._store

    def list_documents(self) -> list[dict[str, Any]]:
        """Return all indexed documents."""
        return self.store.list_documents()

    def get_stats(self) -> dict[str, Any]:
        """Return knowledge base statistics with detail."""
        docs = self.list_documents()
        embedding_dim = getattr(self.embedder, "dimension", 1024)
        total_chunks = self.store.count()
        avg_chunks = round(total_chunks / len(docs), 1) if docs else 0
        return {
            "document_count": len(docs),
            "chunk_count": total_chunks,
            "avg_chunks_per_doc": avg_chunks,
            "embedding_dim": embedding_dim,
            "documents": docs,
        }

    def _resolve_strategy(self, strategy: str, query: str) -> tuple[str, dict[str, Any] | None]:
        effective, decision = self._router.resolve(strategy, query)
        if decision is None:
            self._last_route = None
            return effective, None
        route_meta = {
            "requested": "auto",
            "selected": decision.strategy,
            "reason": decision.reason,
            "confidence": decision.confidence,
        }
        self._last_route = route_meta
        return effective, route_meta

    def _execute_strategy(
        self,
        query: str,
        strategy: str,
        retrieval_k: int,
        document_ids: list[str] | None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        extra: dict[str, Any] = {}
        if strategy == "standard":
            query_vec = self.embedder.encode_queries([query])[0].tolist()
            return self.store.search(query_vec, top_k=retrieval_k, document_ids=document_ids), extra

        if strategy == "hyde":
            return hyde_retrieve(
                query, self.embedder, self.store, top_k=retrieval_k, document_ids=document_ids,
            ), extra

        if strategy == "rewrite":
            rewritten = rewrite_query(query)
            extra["rewritten_query"] = rewritten
            query_vec = self.embedder.encode_queries([rewritten])[0].tolist()
            return self.store.search(query_vec, top_k=retrieval_k, document_ids=document_ids), extra

        if strategy == "multi_query":
            return multi_query_retrieve(
                query, self.embedder, self.store, top_k=retrieval_k, document_ids=document_ids,
            ), extra

        raise ValueError(f"Unknown strategy: {strategy}")

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
        strategy: str = "standard",
        rerank: bool = False,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k relevant chunks using the specified strategy."""
        detail = self.retrieve_with_detail(
            query,
            top_k=top_k,
            document_ids=document_ids,
            strategy=strategy,
            rerank=rerank,
            use_cache=use_cache,
        )
        return detail["results"]

    def retrieve_with_detail(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
        strategy: str = "standard",
        rerank: bool = False,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Retrieve with detailed metadata about the strategy used."""
        if strategy not in self.VALID_STRATEGIES:
            logger.warning("Unknown strategy '%s', falling back to 'standard'", strategy)
            strategy = "standard"

        cache_key_strategy = strategy
        if use_cache:
            cached = self._cache.get(query, cache_key_strategy, top_k, rerank, document_ids)
            if cached is not None:
                telemetry.record(
                    query=query,
                    strategy=cached.get("strategy", strategy),
                    routed_from=cached.get("metadata", {}).get("route", {}).get("selected"),
                    latency_ms=0.0,
                    result_count=len(cached.get("results", [])),
                    cache_hit=True,
                    rerank=rerank,
                )
                return cached

        start = time.time()
        requested_strategy = strategy
        effective_strategy, route_meta = self._resolve_strategy(strategy, query)
        if effective_strategy not in self._router.VALID_TARGETS:
            effective_strategy = "standard"

        retrieval_k = self._retrieval_top_k(top_k, rerank)
        results, strategy_extra = self._execute_strategy(query, effective_strategy, retrieval_k, document_ids)

        rerank_meta: dict[str, Any] = {}
        if rerank and results:
            results, rerank_meta = rerank_candidates(
                query,
                results,
                self.embedder,
                top_k=top_k,
                store=self.store,
                score_alpha=RERANK_SCORE_ALPHA,
            )
            rerank_meta["retrieval_pool"] = retrieval_k
            self._last_rerank_meta = rerank_meta
        else:
            results = apply_relevance_scores(results)
            if results:
                results, threshold_meta = filter_by_relevance_threshold(
                    results, RERANK_MIN_SCORE, top_k=top_k,
                )
                rerank_meta = {"threshold": threshold_meta, "applied": "no_rerank"}

        elapsed_ms = (time.time() - start) * 1000

        strategy_labels = {
            "auto": "自动路由",
            "standard": "标准向量检索",
            "hyde": "假设性文档 (HyDE)",
            "rewrite": "查询重写 (Query Rewrite)",
            "multi_query": "多查询扩展 + RRF 融合",
        }
        metadata: dict[str, Any] = {
            "strategy_label": strategy_labels.get(requested_strategy, requested_strategy),
            "effective_strategy": effective_strategy,
            "original_query": query,
            "reranked": rerank,
            "latency_ms": round(elapsed_ms, 1),
        }
        if route_meta:
            metadata["route"] = route_meta
            metadata["strategy_label"] = (
                f"自动 → {strategy_labels.get(effective_strategy, effective_strategy)}"
            )

        if effective_strategy == "rewrite" and strategy_extra.get("rewritten_query"):
            metadata["rewritten_query"] = strategy_extra["rewritten_query"]

        if rerank and self._last_rerank_meta:
            metadata["rerank"] = self._last_rerank_meta

        payload = {
            "results": results,
            "strategy": requested_strategy,
            "effective_strategy": effective_strategy,
            "rerank": rerank,
            "metadata": metadata,
        }

        if use_cache:
            self._cache.set(query, cache_key_strategy, top_k, rerank, document_ids, payload)

        telemetry.record(
            query=query,
            strategy=effective_strategy,
            routed_from=route_meta.get("selected") if route_meta else None,
            latency_ms=elapsed_ms,
            result_count=len(results),
            cache_hit=False,
            rerank=rerank,
        )

        logger.info(
            "Retrieved %d chunks (requested=%s, effective=%s, rerank=%s, %.0fms) for: %s",
            len(results),
            requested_strategy,
            effective_strategy,
            rerank,
            elapsed_ms,
            query[:50],
        )
        return payload

    def build_context(self, chunks: list[dict[str, Any]]) -> str:
        """Format retrieved chunks into a context string."""
        if not chunks:
            return "（未检索到相关文档内容）"

        parts: list[str] = []
        for i, hit in enumerate(chunks, 1):
            heading = hit.get("heading_path") or "未知章节"
            content = hit.get("content") or ""
            score = hit.get("relevance_score", hit.get("score", 0))
            doc_id = hit.get("document_id") or ""
            parts.append(
                f"【参考资料 {i}】文档：{doc_id}\n"
                f"章节：{heading}\n"
                f"相关度：{score:.4f}\n"
                f"内容：{content}"
            )
        return "\n\n".join(parts)

    def retrieve_and_build_context(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
        strategy: str = "standard",
        rerank: bool = False,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Retrieve chunks and build context in one call."""
        chunks = self.retrieve(
            query, top_k=top_k, document_ids=document_ids, strategy=strategy, rerank=rerank,
        )
        context = self.build_context(chunks)
        return context, chunks

    @staticmethod
    def clear_retrieval_cache() -> None:
        _strategy_cache.clear()

    @staticmethod
    def get_cache_stats() -> dict[str, Any]:
        return _strategy_cache.stats()

    @staticmethod
    def get_telemetry_summary() -> dict[str, Any]:
        return telemetry.summary()
