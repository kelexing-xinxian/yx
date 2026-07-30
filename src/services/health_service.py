"""Health service - system health checks and diagnostics."""
from __future__ import annotations

import logging
import time
from typing import Any

from config.settings import (
    DEEPSEEK_API_KEY,
    USE_MILVUS_LITE,
    USE_MYSQL,
)
from src.core.container import Application
from src.llm.deepseek_client import DeepSeekClient
from src.observability.telemetry import telemetry

logger = logging.getLogger(__name__)


class HealthService:
    """Provides system health checks and diagnostics.
    
    Methods:
        check: Run comprehensive health check
        get_system_status: Get overall system status
        get_kb_stats: Get knowledge base statistics
    """
    
    def __init__(self, app: Application | None = None) -> None:
        self._app = app or Application.get_instance()
    
    def check(self) -> dict[str, Any]:
        """Run comprehensive health check.
        
        Returns:
            dict with health status for each component
        """
        checks = {
            "llm": self._check_llm(),
            "vector_store": self._check_vector_store(),
            "knowledge_base": self._check_knowledge_base(),
            "mysql": self._check_mysql(),
            "telemetry": self._check_telemetry(),
        }
        
        overall = all(
            c["status"] in ("ok", "warn") for c in checks.values()
        )
        
        return {
            "status": "healthy" if overall else "degraded",
            "checks": checks,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    
    def _check_llm(self) -> dict[str, Any]:
        """Check LLM configuration."""
        if not DeepSeekClient.is_configured():
            return {
                "status": "warn",
                "message": "DeepSeek API 未配置",
                "detail": "设置 DEEPSEEK_API_KEY 环境变量",
            }
        return {
            "status": "ok",
            "message": "LLM 已配置",
            "detail": f"模型: deepseek-chat",
        }
    
    def _check_vector_store(self) -> dict[str, Any]:
        """Check vector store connectivity."""
        try:
            retriever = self._app.retriever
            count = retriever.store.count()
            mode = "Milvus Lite" if USE_MILVUS_LITE else "Remote Milvus"
            return {
                "status": "ok",
                "message": f"向量库在线 ({mode})",
                "detail": f"集合含 {count} 条向量",
            }
        except Exception as e:
            return {
                "status": "error",
                "message": "向量库连接失败",
                "detail": str(e),
            }
    
    def _check_knowledge_base(self) -> dict[str, Any]:
        """Check knowledge base status."""
        try:
            retriever = self._app.retriever
            docs = retriever.list_documents()
            return {
                "status": "ok",
                "message": "知识库就绪",
                "detail": f"{len(docs)} 个文档",
            }
        except Exception as e:
            return {
                "status": "error",
                "message": "知识库异常",
                "detail": str(e),
            }
    
    def _check_mysql(self) -> dict[str, Any]:
        """Check MySQL connectivity."""
        if not USE_MYSQL:
            return {
                "status": "warn",
                "message": "MySQL 未启用",
                "detail": "可选功能，不影响核心功能",
            }
        
        try:
            from src.storage.mysql_store import MySQLStore
            if MySQLStore.is_enabled():
                return {
                    "status": "ok",
                    "message": "MySQL 已连接",
                    "detail": "数据持久化可用",
                }
        except Exception as e:
            return {
                "status": "error",
                "message": "MySQL 连接失败",
                "detail": str(e),
            }
        
        return {
            "status": "warn",
            "message": "MySQL 未配置",
            "detail": "设置 MYSQL_PASSWORD 启用",
        }
    
    def _check_telemetry(self) -> dict[str, Any]:
        """Check telemetry status."""
        summary = telemetry.summary()
        return {
            "status": "ok",
            "message": "遥测正常",
            "detail": f"已记录 {summary['total_queries']} 次查询",
        }
    
    def get_kb_stats(self) -> dict[str, Any]:
        """Get knowledge base statistics."""
        try:
            return self._app.retriever.get_stats()
        except Exception as e:
            return {
                "error": str(e),
                "document_count": 0,
                "chunk_count": 0,
            }