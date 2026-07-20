"""Shared document ingestion pipeline for the RAG knowledge base."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from config.settings import DATA_CHUNKS_DIR, DATA_MARKDOWN_DIR, DATA_RAW_DIR, ensure_dirs
from src.document_parser.mineru_client import MinerUClient, MinerUError
from src.embedding.bge_embedder import BGEEmbedder
from src.pipeline.file_types import FileCategory, category_label, validate_file
from src.storage.mysql_store import MySQLStore
from src.text_splitter.smart_splitter import SmartSplitter
from src.vector_store.milvus_store import MilvusStore

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float], None]


def document_id_from_source(source: str) -> str:
    """Derive a stable document ID from URL or file path."""
    if source.startswith("http://") or source.startswith("https://"):
        path = urlparse(source).path
        name = Path(path).stem or "document"
    else:
        name = Path(source).stem
    return name.replace(" ", "_")


@dataclass
class IngestResult:
    document_id: str
    source: str
    chunk_count: int
    total_entities: int
    message: str


class IngestPipeline:
    """End-to-end ingestion: parse -> chunk -> embed -> Milvus."""

    def __init__(
        self,
        mineru: MinerUClient | None = None,
        splitter: SmartSplitter | None = None,
        embedder: BGEEmbedder | None = None,
        store: MilvusStore | None = None,
        mysql: MySQLStore | None = None,
    ) -> None:
        self._mineru = mineru
        self._splitter = splitter
        self._embedder = embedder
        self._store = store
        self._mysql = mysql

    @property
    def mineru(self) -> MinerUClient:
        if self._mineru is None:
            self._mineru = MinerUClient()
        return self._mineru

    @property
    def splitter(self) -> SmartSplitter:
        if self._splitter is None:
            self._splitter = SmartSplitter()
        return self._splitter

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

    @property
    def mysql(self) -> MySQLStore | None:
        if not MySQLStore.is_enabled():
            return None
        if self._mysql is None:
            self._mysql = MySQLStore()
        return self._mysql

    def delete_document(self, document_id: str) -> int:
        """Delete document from Milvus and MySQL."""
        deleted = self.store.delete_document(document_id)
        if self.mysql:
            self.mysql.delete_document(document_id)
        return deleted

    def _delete_document_everywhere(self, document_id: str) -> None:
        self.store.delete_document(document_id)
        if self.mysql:
            self.mysql.delete_document(document_id)

    def _report(self, callback: ProgressCallback | None, message: str, progress: float) -> None:
        logger.info("%s (%.0f%%)", message, progress * 100)
        if callback:
            callback(message, progress)

    def ingest_file(
        self,
        file_path: str | Path,
        document_id: str | None = None,
        *,
        replace: bool = True,
        on_progress: ProgressCallback | None = None,
    ) -> IngestResult:
        """Ingest a local document file into the knowledge base."""
        ensure_dirs()
        src = Path(file_path)
        if not src.exists():
            raise FileNotFoundError(f"File not found: {src}")

        category = validate_file(src)
        doc_id = document_id or document_id_from_source(str(src))
        raw_copy = DATA_RAW_DIR / src.name
        if not raw_copy.exists() or raw_copy.stat().st_size != src.stat().st_size:
            shutil.copy2(src, raw_copy)

        output_dir = DATA_MARKDOWN_DIR / doc_id
        output_dir.mkdir(parents=True, exist_ok=True)

        if category is FileCategory.DIRECT_TEXT:
            self._report(on_progress, f"正在读取{category_label(category)}文件...", 0.1)
            md_path = self._prepare_text_markdown(src, output_dir)
        else:
            self._report(on_progress, "正在上传并解析文档（MinerU）...", 0.05)
            md_path = self.mineru.parse_file_to_markdown(src, output_dir, on_progress=on_progress)

        return self._process_markdown(
            md_path,
            doc_id,
            source=src.name,
            source_type="file",
            file_extension=src.suffix.lower(),
            raw_file_path=raw_copy,
            file_size_bytes=src.stat().st_size,
            replace=replace,
            on_progress=on_progress,
        )

    def _prepare_text_markdown(self, src: Path, output_dir: Path) -> Path:
        """Copy or convert plain-text / markdown files for chunking."""
        md_path = output_dir / f"{src.stem}.md"
        if src.suffix.lower() in {".md", ".markdown"}:
            shutil.copy2(src, md_path)
        else:
            text = src.read_text(encoding="utf-8")
            md_path.write_text(text, encoding="utf-8")
        return md_path

    def ingest_url(
        self,
        url: str,
        document_id: str | None = None,
        *,
        replace: bool = True,
        on_progress: ProgressCallback | None = None,
    ) -> IngestResult:
        """Ingest a remote document URL into the knowledge base."""
        ensure_dirs()
        doc_id = document_id or document_id_from_source(url)

        self._report(on_progress, "正在解析远程文档（MinerU）...", 0.05)
        output_dir = DATA_MARKDOWN_DIR / doc_id
        md_path = self.mineru.parse_url_to_markdown(url, output_dir)

        return self._process_markdown(
            md_path,
            doc_id,
            source=url,
            source_type="url",
            replace=replace,
            on_progress=on_progress,
        )

    def ingest_markdown(
        self,
        md_path: str | Path,
        document_id: str | None = None,
        source: str | None = None,
        *,
        replace: bool = True,
        on_progress: ProgressCallback | None = None,
    ) -> IngestResult:
        """Ingest an existing Markdown file (skip MinerU)."""
        ensure_dirs()
        path = Path(md_path)
        if not path.exists():
            raise FileNotFoundError(f"Markdown file not found: {path}")

        doc_id = document_id or path.stem
        return self._process_markdown(
            path,
            doc_id,
            source=source or path.name,
            source_type="markdown",
            replace=replace,
            on_progress=on_progress,
        )

    def _process_markdown(
        self,
        md_path: Path,
        document_id: str,
        source: str,
        *,
        source_type: str = "file",
        file_extension: str | None = None,
        raw_file_path: Path | None = None,
        file_size_bytes: int | None = None,
        replace: bool,
        on_progress: ProgressCallback | None,
    ) -> IngestResult:
        if replace and self.store.has_document(document_id):
            self._report(on_progress, f"移除旧版本「{document_id}」...", 0.45)
            self._delete_document_everywhere(document_id)

        self._report(on_progress, "智能切块中...", 0.5)
        chunks = self.splitter.split_file(md_path, document_id=document_id, source=source)
        chunk_dicts = [c.to_dict() for c in chunks]

        chunks_path = DATA_CHUNKS_DIR / f"{document_id}_chunks.json"
        self.splitter.save_chunks(chunks, chunks_path)

        if not chunks:
            total = self.store.count()
            return IngestResult(
                document_id=document_id,
                source=source,
                chunk_count=0,
                total_entities=total,
                message="未生成有效文本块，请检查文档内容。",
            )

        self._report(on_progress, "生成向量嵌入（BGE）...", 0.65)
        texts = [c["content"] for c in chunk_dicts]
        embeddings = self.embedder.encode_documents(texts)
        embedding_lists = embeddings.tolist()

        mysql_warning = None
        if self.mysql:
            self._report(on_progress, "写入 MySQL 原数据库...", 0.85)
            try:
                self.mysql.save_ingest_result(
                    document_id=document_id,
                    source=source,
                    source_type=source_type,
                    chunk_dicts=chunk_dicts,
                    md_path=md_path,
                    chunks_json_path=chunks_path,
                    file_extension=file_extension,
                    raw_file_path=raw_file_path,
                    file_size_bytes=file_size_bytes,
                )
            except Exception as e:
                mysql_warning = f"MySQL 写入失败（不影响向量检索）：{e}"
                logger.warning("MySQL 写入失败，已降级为仅 Milvus 模式: %s", e)

        self._report(on_progress, "写入向量数据库...", 0.92)
        self.store.create_collection_if_not_exists()
        inserted = self.store.insert_chunks(chunk_dicts, embedding_lists)

        total = self.store.count()

        self._report(on_progress, "入库完成", 1.0)
        msg = f"成功入库 {inserted} 个片段"
        if mysql_warning:
            msg += f"\n⚠️ {mysql_warning}"
        return IngestResult(
            document_id=document_id,
            source=source,
            chunk_count=inserted,
            total_entities=total,
            message=msg,
        )
