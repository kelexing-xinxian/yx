"""RAG retriever: vector search + context building."""

from __future__ import annotations

import logging
from typing import Any

from src.embedding.bge_embedder import BGEEmbedder
from src.vector_store.milvus_store import MilvusStore

logger = logging.getLogger(__name__)


class RAGRetriever:
    """Retrieve relevant document chunks and build LLM context."""

    def __init__(
        self,
        embedder: BGEEmbedder | None = None,
        store: MilvusStore | None = None,
    ) -> None:
        self._embedder = embedder
        self._store = store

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

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Retrieve top-k relevant chunks for a query."""
        query_vec = self.embedder.encode_queries([query])[0].tolist()
        results = self.store.search(query_vec, top_k=top_k)
        logger.info("Retrieved %d chunks for query: %s", len(results), query[:50])
        return results

    def build_context(self, chunks: list[dict[str, Any]]) -> str:
        """Format retrieved chunks into a context string for the LLM."""
        if not chunks:
            return "（未检索到相关文档内容）"

        parts: list[str] = []
        for i, hit in enumerate(chunks, 1):
            heading = hit.get("heading_path") or "未知章节"
            content = hit.get("content") or ""
            score = hit.get("score", 0)
            parts.append(
                f"【参考资料 {i}】章节：{heading}\n"
                f"相似度：{score:.4f}\n"
                f"内容：{content}"
            )
        return "\n\n".join(parts)

    def retrieve_and_build_context(
        self,
        query: str,
        top_k: int = 5,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Retrieve chunks and build context in one call."""
        chunks = self.retrieve(query, top_k=top_k)
        context = self.build_context(chunks)
        return context, chunks
