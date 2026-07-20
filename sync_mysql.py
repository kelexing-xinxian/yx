#!/usr/bin/env python3
"""Sync existing local chunk JSON files into MySQL database yingjianzhushou."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DATA_CHUNKS_DIR, ensure_dirs  # noqa: E402
from src.storage.mysql_store import MySQLStore  # noqa: E402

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync local RAG data to MySQL")
    parser.add_argument(
        "--doc-id",
        type=str,
        help="Sync only one document ID (matches {doc_id}_chunks.json)",
    )
    parser.add_argument(
        "--init-only",
        action="store_true",
        help="Only create database and tables",
    )
    args = parser.parse_args()

    if not MySQLStore.is_enabled():
        logger.error(
            "MySQL 未启用：请在 .env 中设置 MYSQL_PASSWORD，或运行 python setup_mysql.py"
        )
        sys.exit(1)

    ensure_dirs()
    store = MySQLStore()
    store.ensure_schema()

    if args.init_only:
        print(f"数据库 `{store.database}` 表结构已就绪。")
        return

    pattern = f"{args.doc_id}_chunks.json" if args.doc_id else "*_chunks.json"
    files = sorted(DATA_CHUNKS_DIR.glob(pattern))
    if not files:
        print("未找到可同步的 chunks JSON 文件。")
        return

    total_chunks = 0
    for path in files:
        try:
            count = store.sync_from_chunks_json(path)
            total_chunks += count
            print(f"✅ {path.name} → {count} 片段")
        except Exception as e:
            logger.error("同步失败 %s: %s", path.name, e)

    docs = store.list_documents()
    print(f"\n完成：同步 {len(files)} 个文件，共 {total_chunks} 片段。")
    print(f"MySQL 数据库 `{store.database}` 现有 {len(docs)} 个文档。")


if __name__ == "__main__":
    main()
