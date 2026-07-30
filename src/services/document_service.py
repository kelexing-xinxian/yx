"""Document service - handles document management operations.

Provides document upload, deletion, listing, and classification.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

from config.settings import EXCLUDE_TEST_DOCS_DEFAULT
from src.core.container import Application
from src.document_parser.mineru_client import MinerUError
from src.pipeline.ingest import document_id_from_source
from src.storage.mysql_store import MySQLStore

logger = logging.getLogger(__name__)


class DocumentService:
    """Manages document lifecycle: upload, delete, list, classify.
    
    Methods:
        upload: Ingest and classify a document
        delete: Remove a document and its chunks
        list_documents: Get all indexed documents
        get_stats: Get knowledge base statistics
    """
    
    def __init__(self, app: Application | None = None) -> None:
        self._app = app or Application.get_instance()
    
    def upload(
        self,
        file_obj: Any,
        custom_doc_id: str = "",
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> dict[str, Any]:
        """Upload and ingest a document.
        
        Args:
            file_obj: File path or Gradio file object
            custom_doc_id: Optional custom document ID
            progress_callback: Optional progress callback(message, percentage)
            
        Returns:
            dict with keys: success, message, document_id, chunk_count, total_entities
        """
        if file_obj is None:
            return {
                "success": False,
                "message": "请先选择文件。",
            }
        
        file_path = Path(file_obj if isinstance(file_obj, str) else file_obj)
        doc_id = custom_doc_id.strip() or document_id_from_source(file_path.name)
        
        def on_progress(message: str, pct: float) -> None:
            if progress_callback:
                progress_callback(message, pct)
        
        try:
            pipeline = self._app.pipeline
            result = pipeline.ingest_file(
                file_path,
                document_id=doc_id,
                replace=True,
                on_progress=on_progress,
            )
            
            catalog = self._app.catalog
            catalog.classify_document(result.document_id, result.chunk_count)
            
            mysql_note = ""
            if MySQLStore.is_enabled():
                mysql_note = "\nMySQL：已同步至 yingjianzhushou"
            
            return {
                "success": True,
                "message": (
                    f"入库成功：{result.message}\n"
                    f"文档 ID：{result.document_id}\n"
                    f"来源：{result.source}\n"
                    f"本次入库：{result.chunk_count} 片段\n"
                    f"知识库总计：{result.total_entities} 片段"
                    f"{mysql_note}"
                ),
                "document_id": result.document_id,
                "chunk_count": result.chunk_count,
                "total_entities": result.total_entities,
            }
        except (MinerUError, FileNotFoundError, ValueError) as e:
            logger.warning("Upload failed: %s", e)
            return {
                "success": False,
                "message": f"入库失败：{e}",
            }
        except Exception as e:
            logger.exception("Upload failed: %s", e)
            return {
                "success": False,
                "message": f"入库失败：系统错误，请稍后重试。（{type(e).__name__}）",
            }
    
    def delete(self, doc_id: str) -> dict[str, Any]:
        """Delete a document and its chunks.
        
        Args:
            doc_id: Document ID to delete
            
        Returns:
            dict with keys: success, message, deleted_chunks
        """
        if not doc_id:
            return {
                "success": False,
                "message": "请选择要删除的文档。",
            }
        
        try:
            retriever = self._app.retriever
            deleted = retriever.store.delete_document(doc_id)
            
            mysql_note = ""
            if MySQLStore.is_enabled():
                try:
                    MySQLStore().delete_document(doc_id)
                    mysql_note = "，MySQL 已同步"
                except Exception as e:
                    logger.error("MySQL delete failed for %s: %s", doc_id, e)
                    return {
                        "success": False,
                        "message": f"Milvus 已删除 {deleted} 片段，但 MySQL 删除失败：{e}",
                        "deleted_chunks": deleted,
                    }
            
            return {
                "success": True,
                "message": f"已删除文档「{doc_id}」（{deleted} 个片段{mysql_note}）。",
                "deleted_chunks": deleted,
            }
        except Exception as e:
            logger.exception("Delete failed for %s: %s", doc_id, e)
            return {
                "success": False,
                "message": f"删除失败：{e}",
            }
    
    def delete_all(self) -> dict[str, Any]:
        """Delete all documents."""
        try:
            retriever = self._app.retriever
            docs = retriever.list_documents()
            total_deleted = 0
            
            for doc in docs:
                doc_id = doc.get("document_id", "")
                if doc_id:
                    deleted = retriever.store.delete_document(doc_id)
                    total_deleted += deleted
                    if MySQLStore.is_enabled():
                        try:
                            MySQLStore().delete_document(doc_id)
                        except Exception:
                            pass
            
            return {
                "success": True,
                "message": f"已清空知识库，共删除 {total_deleted} 个片段。",
                "total_deleted": total_deleted,
            }
        except Exception as e:
            logger.exception("Delete all failed: %s", e)
            return {
                "success": False,
                "message": f"清空失败：{e}",
            }
    
    def list_documents(self) -> list[dict[str, Any]]:
        """List all indexed documents."""
        return self._app.retriever.list_documents()
    
    def get_stats(self) -> dict[str, Any]:
        """Get knowledge base statistics."""
        return self._app.retriever.get_stats()
    
    def get_categories(self) -> list[str]:
        """Get all document categories."""
        catalog = self._app.catalog
        categories = catalog.list_categories()
        if EXCLUDE_TEST_DOCS_DEFAULT and "测试数据" not in categories:
            categories.append("测试数据")
        return categories