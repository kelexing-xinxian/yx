-- MySQL init for Docker (docker-entrypoint-initdb.d)
-- Database `yingjianzhushou` is also created via MYSQL_DATABASE env var.

CREATE DATABASE IF NOT EXISTS yingjianzhushou
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE yingjianzhushou;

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
