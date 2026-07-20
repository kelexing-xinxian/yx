#!/usr/bin/env python3
"""Rebuild Milvus Lite vector store from local chunks JSON files."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DATA_CHUNKS_DIR, MILVUS_LITE_PATH, ensure_dirs  # noqa: E402
from src.embedding.bge_embedder import BGEEmbedder  # noqa: E402
from src.vector_store.milvus_store import MilvusStore  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def rebuild(*, force: bool = False) -> int:
    """Delete corrupted Milvus data and re-index from chunks JSON."""
    ensure_dirs()
    db_path = Path(MILVUS_LITE_PATH)

    chunk_files = sorted(DATA_CHUNKS_DIR.glob("*_chunks.json"))
    if not chunk_files:
        print("未找到 data/chunks/*_chunks.json，无法重建向量库。")
        return 1

    if db_path.exists():
        if not force:
            print(f"将删除并重建向量库：{db_path}")
            print("请确保已停止 app.py，避免 Milvus 文件锁冲突。")
        shutil.rmtree(db_path, ignore_errors=True)
        logger.info("Removed old Milvus data at %s", db_path)

    store = MilvusStore()
    embedder = BGEEmbedder()
    total_chunks = 0
    doc_count = 0

    for path in chunk_files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.error("读取失败 %s: %s", path.name, e)
            continue

        if not data:
            logger.warning("跳过空文件 %s", path.name)
            continue

        document_id = data[0].get("document_id", path.stem.replace("_chunks", ""))
        texts = [item["content"] for item in data]
        logger.info("Embedding %s (%d chunks)...", document_id, len(data))
        embeddings = embedder.encode_documents(texts).tolist()
        inserted = store.insert_chunks(data, embeddings)
        total_chunks += inserted
        doc_count += 1
        print(f"✅ {document_id}: {inserted} 片段")

    entity_count = store.count()
    store._ensure_loaded()
    print(f"\n重建完成：{doc_count} 个文档，{total_chunks} 个片段，Milvus 实体数 {entity_count}")
    return 0 if entity_count > 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild Milvus Lite from chunks JSON")
    parser.add_argument("-y", "--yes", action="store_true", help="Skip confirmation prompt")
    args = parser.parse_args()
    sys.exit(rebuild(force=args.yes))


if __name__ == "__main__":
    main()
