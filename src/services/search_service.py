"""Search service - handles semantic search operations.

Provides knowledge base search with multiple retrieval strategies.
"""
from __future__ import annotations

import logging
from typing import Any

from config.settings import (
    EXCLUDE_TEST_DOCS_DEFAULT,
    RAG_TOP_K,
    SEARCH_PAGE_SIZE,
)
from src.core.container import Application

logger = logging.getLogger(__name__)


class SearchService:
    """Handles semantic search and knowledge retrieval.
    
    Methods:
        search: Execute semantic search with configurable strategies
        get_search_strategies: List available search strategies
    """
    
    VALID_STRATEGIES = {"auto", "standard", "hyde", "rewrite", "multi_query"}
    
    def __init__(self, app: Application | None = None) -> None:
        self._app = app or Application.get_instance()
    
    def search(
        self,
        query: str,
        top_k: int = RAG_TOP_K,
        strategy: str = "auto",
        rerank: bool = False,
        category: str = "全部",
        selected_docs: list[str] | None = None,
        exclude_test: bool = True,
    ) -> dict[str, Any]:
        """Execute semantic search.
        
        Args:
            query: Search query text
            top_k: Number of results to return
            strategy: Retrieval strategy (auto/standard/hyde/rewrite/multi_query)
            rerank: Whether to apply re-ranking
            category: Filter by document category
            selected_docs: Specific document IDs to search
            exclude_test: Exclude test documents
            
        Returns:
            dict with keys: chunks, total, strategy, routed_from, elapsed_ms
        """
        if not query.strip():
            return {
                "chunks": [],
                "total": 0,
                "strategy": strategy,
                "error": "查询不能为空",
            }
        
        retriever = self._app.retriever
        catalog = self._app.catalog
        
        doc_ids = None
        if category != "全部":
            if selected_docs:
                doc_ids = selected_docs
            else:
                doc_ids = catalog.get_document_ids_by_category(category)
                if exclude_test and "测试数据" in category:
                    pass
                elif exclude_test and doc_ids:
                    test_ids = catalog.get_document_ids_by_category("测试数据")
                    if test_ids:
                        doc_ids = [d for d in doc_ids if d not in test_ids]
                if not doc_ids:
                    return {
                        "chunks": [],
                        "total": 0,
                        "strategy": strategy,
                        "message": f"分类「{category}」下暂无文档",
                    }
        
        if selected_docs and not doc_ids:
            doc_ids = selected_docs
        
        try:
            result = retriever.retrieve_with_detail(
                query.strip(),
                top_k=top_k,
                strategy=strategy,
                rerank=rerank,
                document_ids=doc_ids,
            )
            
            chunks = result.get("results", [])
            metadata = result.get("metadata", {})
            
            return {
                "chunks": chunks,
                "total": len(chunks),
                "strategy": result.get("strategy", strategy),
                "routed_from": metadata.get("route", {}).get("selected") if metadata.get("route") else None,
                "elapsed_ms": metadata.get("latency_ms", 0),
            }
        except Exception as e:
            logger.exception("Search failed: %s", e)
            return {
                "chunks": [],
                "total": 0,
                "strategy": strategy,
                "error": f"搜索失败：{e}",
            }
    
    def get_strategies(self) -> list[dict[str, str]]:
        """Get available search strategies with descriptions."""
        return [
            {"id": "auto", "name": "自动", "desc": "智能路由选择最优策略"},
            {"id": "standard", "name": "标准", "desc": "直接向量相似度检索"},
            {"id": "hyde", "name": "HyDE", "desc": "假设文档嵌入增强召回"},
            {"id": "rewrite", "name": "重写", "desc": "查询重写后再检索"},
            {"id": "multi_query", "name": "多查询", "desc": "多路查询扩展RRF融合"},
        ]