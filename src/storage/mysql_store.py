"""MySQL persistence for RAG original data (documents, chunks, markdown)."""

from __future__ import annotations

import hashlib
import json
import logging
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Generator

import pymysql
from pymysql.cursors import DictCursor

from config.settings import (
    DATA_CHUNKS_DIR,
    DATA_MARKDOWN_DIR,
    DATA_RAW_DIR,
    MILVUS_COLLECTION,
    MYSQL_CHARSET,
    MYSQL_DATABASE,
    MYSQL_HOST,
    MYSQL_PASSWORD,
    MYSQL_PORT,
    MYSQL_USER,
    USE_MYSQL,
)

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    document_id       VARCHAR(128)  NOT NULL PRIMARY KEY,
    source            VARCHAR(512)  NOT NULL,
    source_type       VARCHAR(32)   NOT NULL DEFAULT 'file',
    file_extension    VARCHAR(32)   NULL,
    raw_file_path     VARCHAR(1024) NULL,
    markdown_dir      VARCHAR(1024) NULL,
    markdown_file     VARCHAR(1024) NULL,
    chunks_json_path  VARCHAR(1024) NULL,
    chunk_count       INT UNSIGNED  NOT NULL DEFAULT 0,
    milvus_collection VARCHAR(128)  NOT NULL DEFAULT 'rag_knowledge_base',
    status            VARCHAR(32)   NOT NULL DEFAULT 'indexed',
    file_size_bytes   BIGINT UNSIGNED NULL,
    created_at        DATETIME(3)   NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    updated_at        DATETIME(3)   NOT NULL DEFAULT CURRENT_TIMESTAMP(3)
                    ON UPDATE CURRENT_TIMESTAMP(3),
    indexed_at        DATETIME(3)   NULL,
    KEY idx_documents_status (status),
    KEY idx_documents_created (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id          VARCHAR(64)   NOT NULL PRIMARY KEY,
    document_id       VARCHAR(128)  NOT NULL,
    chunk_index       INT UNSIGNED  NOT NULL,
    content           MEDIUMTEXT    NOT NULL,
    heading           VARCHAR(512)  NOT NULL DEFAULT '',
    heading_path      VARCHAR(1024) NOT NULL DEFAULT '',
    source            VARCHAR(512)  NOT NULL DEFAULT '',
    created_at        DATETIME(3)   NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    UNIQUE KEY uk_chunks_doc_index (document_id, chunk_index),
    KEY idx_chunks_document (document_id),
    CONSTRAINT fk_chunks_document
        FOREIGN KEY (document_id) REFERENCES documents(document_id)
        ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS markdown_artifacts (
    document_id       VARCHAR(128)  NOT NULL PRIMARY KEY,
    markdown_content  LONGTEXT      NOT NULL,
    markdown_path     VARCHAR(1024) NULL,
    created_at        DATETIME(3)   NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    updated_at        DATETIME(3)   NOT NULL DEFAULT CURRENT_TIMESTAMP(3)
                    ON UPDATE CURRENT_TIMESTAMP(3),
    CONSTRAINT fk_markdown_document
        FOREIGN KEY (document_id) REFERENCES documents(document_id)
        ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS document_versions (
    id                BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
    document_id       VARCHAR(128)  NOT NULL,
    content_hash      CHAR(64)      NOT NULL,
    chunk_count       INT UNSIGNED  NOT NULL DEFAULT 0,
    version_no        INT UNSIGNED  NOT NULL DEFAULT 1,
    created_at        DATETIME(3)   NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    KEY idx_doc_versions_doc (document_id),
    CONSTRAINT fk_versions_document
        FOREIGN KEY (document_id) REFERENCES documents(document_id)
        ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
"""


class MySQLStore:
    """Store original RAG data in MySQL database `yingjianzhushou`."""

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        user: str | None = None,
        password: str | None = None,
        database: str | None = None,
        charset: str | None = None,
    ) -> None:
        self.host = host or MYSQL_HOST
        self.port = port or MYSQL_PORT
        self.user = user or MYSQL_USER
        self.password = password if password is not None else MYSQL_PASSWORD
        self.database = database or MYSQL_DATABASE
        self.charset = charset or MYSQL_CHARSET
        self._schema_ready = False

    @staticmethod
    def is_enabled() -> bool:
        return USE_MYSQL

    def health_check(self) -> dict[str, Any]:
        """Check MySQL connection and database accessibility."""
        if not self.is_enabled():
            return {
                "status": "disabled",
                "host": self.host,
                "port": self.port,
                "database": self.database,
                "error": "未配置 MYSQL_PASSWORD 或 USE_MYSQL=false",
            }
        try:
            with self._connection(with_db=True) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1 AS ping")
                    cur.fetchone()
                    try:
                        cur.execute("SELECT COUNT(*) AS cnt FROM documents")
                        row = cur.fetchone() or {"cnt": 0}
                        doc_count = int(row.get("cnt", 0))
                    except Exception:
                        doc_count = None
            return {
                "status": "ok",
                "host": self.host,
                "port": self.port,
                "database": self.database,
                "document_count": doc_count if doc_count is not None else 0,
            }
        except Exception as e:
            err = str(e)
            # Server reachable but schema missing — try ping without DB
            if "Unknown database" in err or "1049" in err:
                try:
                    with self._connection(with_db=False) as conn:
                        with conn.cursor() as cur:
                            cur.execute("SELECT 1 AS ping")
                            cur.fetchone()
                    return {
                        "status": "warn",
                        "host": self.host,
                        "port": self.port,
                        "database": self.database,
                        "error": f"数据库 `{self.database}` 未初始化，请运行 setup_mysql.py",
                    }
                except Exception as inner:
                    err = str(inner)
            return {
                "status": "error",
                "host": self.host,
                "port": self.port,
                "database": self.database,
                "error": err,
            }

    @contextmanager
    def _connection(self, *, with_db: bool = True) -> Generator[pymysql.Connection, None, None]:
        conn = pymysql.connect(
            host=self.host,
            port=self.port,
            user=self.user,
            password=self.password,
            database=self.database if with_db else None,
            charset=self.charset,
            cursorclass=DictCursor,
            autocommit=False,
        )
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def ensure_schema(self) -> None:
        """Create database and tables if they do not exist."""
        if self._schema_ready:
            return

        with self._connection(with_db=False) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"CREATE DATABASE IF NOT EXISTS `{self.database}` "
                    f"DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
                )

        with self._connection() as conn:
            with conn.cursor() as cur:
                for statement in SCHEMA_SQL.strip().split(";"):
                    stmt = statement.strip()
                    if stmt:
                        cur.execute(stmt)

        self._schema_ready = True
        logger.info("MySQL schema ready in database '%s'", self.database)

    def delete_document(self, document_id: str) -> int:
        """Delete document and related chunks/markdown from MySQL."""
        self.ensure_schema()
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) AS cnt FROM chunks WHERE document_id = %s", (document_id,))
                row = cur.fetchone() or {"cnt": 0}
                deleted = int(row["cnt"])
                cur.execute("DELETE FROM documents WHERE document_id = %s", (document_id,))
        logger.info("Deleted document '%s' from MySQL (%d chunks)", document_id, deleted)
        return deleted

    def save_ingest_result(
        self,
        *,
        document_id: str,
        source: str,
        source_type: str,
        chunk_dicts: list[dict[str, Any]],
        md_path: Path,
        chunks_json_path: Path,
        file_extension: str | None = None,
        raw_file_path: Path | None = None,
        file_size_bytes: int | None = None,
    ) -> None:
        """Persist document metadata, chunks, and markdown after ingestion."""
        self.ensure_schema()

        markdown_dir = md_path.parent
        markdown_content = md_path.read_text(encoding="utf-8")
        now = datetime.now()

        doc_row = {
            "document_id": document_id,
            "source": source[:512],
            "source_type": source_type,
            "file_extension": (file_extension or Path(source).suffix.lower())[:32] or None,
            "raw_file_path": str(raw_file_path) if raw_file_path else None,
            "markdown_dir": str(markdown_dir),
            "markdown_file": str(md_path),
            "chunks_json_path": str(chunks_json_path),
            "chunk_count": len(chunk_dicts),
            "milvus_collection": MILVUS_COLLECTION,
            "status": "indexed",
            "file_size_bytes": file_size_bytes,
            "indexed_at": now,
        }

        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM documents WHERE document_id = %s", (document_id,))
                cur.execute(
                    """
                    INSERT INTO documents (
                        document_id, source, source_type, file_extension,
                        raw_file_path, markdown_dir, markdown_file, chunks_json_path,
                        chunk_count, milvus_collection, status, file_size_bytes, indexed_at
                    ) VALUES (
                        %(document_id)s, %(source)s, %(source_type)s, %(file_extension)s,
                        %(raw_file_path)s, %(markdown_dir)s, %(markdown_file)s, %(chunks_json_path)s,
                        %(chunk_count)s, %(milvus_collection)s, %(status)s, %(file_size_bytes)s, %(indexed_at)s
                    )
                    """,
                    doc_row,
                )

                chunk_rows = []
                for item in chunk_dicts:
                    meta = item.get("metadata") or {}
                    chunk_rows.append(
                        (
                            item["chunk_id"],
                            item["document_id"],
                            int(meta.get("chunk_index", 0)),
                            item["content"],
                            (meta.get("heading") or "")[:512],
                            (meta.get("heading_path") or "")[:1024],
                            (meta.get("source") or source)[:512],
                        )
                    )

                if chunk_rows:
                    cur.executemany(
                        """
                        INSERT INTO chunks (
                            chunk_id, document_id, chunk_index, content,
                            heading, heading_path, source
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        chunk_rows,
                    )

                cur.execute(
                    """
                    INSERT INTO markdown_artifacts (document_id, markdown_content, markdown_path)
                    VALUES (%s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                        markdown_content = VALUES(markdown_content),
                        markdown_path = VALUES(markdown_path),
                        updated_at = CURRENT_TIMESTAMP(3)
                    """,
                    (document_id, markdown_content, str(md_path)),
                )

        self.record_document_version(document_id, chunk_dicts)

        logger.info(
            "Saved document '%s' to MySQL: %d chunks, markdown %d chars",
            document_id,
            len(chunk_dicts),
            len(markdown_content),
        )

    @staticmethod
    def _content_hash(chunk_dicts: list[dict[str, Any]]) -> str:
        payload = "\n".join(item.get("content", "") for item in chunk_dicts)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def record_document_version(self, document_id: str, chunk_dicts: list[dict[str, Any]]) -> int:
        """Append a version row when document content changes."""
        self.ensure_schema()
        content_hash = self._content_hash(chunk_dicts)
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT content_hash, version_no
                    FROM document_versions
                    WHERE document_id = %s
                    ORDER BY version_no DESC
                    LIMIT 1
                    """,
                    (document_id,),
                )
                last = cur.fetchone()
                if last and last["content_hash"] == content_hash:
                    return int(last["version_no"])

                version_no = int(last["version_no"]) + 1 if last else 1
                cur.execute(
                    """
                    INSERT INTO document_versions (document_id, content_hash, chunk_count, version_no)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (document_id, content_hash, len(chunk_dicts), version_no),
                )
        logger.info("Recorded document version v%d for '%s'", version_no, document_id)
        return version_no

    def list_documents(self) -> list[dict[str, Any]]:
        """List documents stored in MySQL."""
        self.ensure_schema()
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT document_id, source, chunk_count, status, created_at, indexed_at
                    FROM documents
                    ORDER BY document_id
                    """
                )
                return list(cur.fetchall())

    def sync_from_chunks_json(self, chunks_json_path: Path) -> int:
        """Import one chunks JSON file and related markdown into MySQL."""
        data = json.loads(chunks_json_path.read_text(encoding="utf-8"))
        if not data:
            return 0

        document_id = data[0]["document_id"]
        source = (data[0].get("metadata") or {}).get("source") or document_id

        md_dir = DATA_MARKDOWN_DIR / document_id
        md_candidates = sorted(md_dir.rglob("*.md"), key=lambda p: p.stat().st_size, reverse=True)
        if not md_candidates:
            raise FileNotFoundError(f"No markdown file found for document '{document_id}'")

        md_path = md_candidates[0]
        raw_candidates = list(DATA_RAW_DIR.glob("*"))
        raw_path = next((p for p in raw_candidates if document_id in p.stem or p.stem in document_id), None)

        self.save_ingest_result(
            document_id=document_id,
            source=source,
            source_type="file",
            chunk_dicts=data,
            md_path=md_path,
            chunks_json_path=chunks_json_path,
            raw_file_path=raw_path,
            file_size_bytes=raw_path.stat().st_size if raw_path and raw_path.exists() else None,
        )
        return len(data)
