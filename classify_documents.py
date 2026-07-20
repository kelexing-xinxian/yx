#!/usr/bin/env python3
"""Auto-classify all documents in the knowledge base."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.retriever import RAGRetriever  # noqa: E402
from src.storage.document_catalog import DocumentCatalog  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def main() -> None:
    retriever = RAGRetriever()
    docs = retriever.list_documents()
    if not docs:
        print("知识库暂无文档。")
        return

    catalog = DocumentCatalog()
    summary = catalog.sync_from_store(docs)
    print(f"已归类 {summary['document_count']} 篇文档，{summary['category_count']} 个分类：")
    for cat, items in summary["categories"].items():
        print(f"\n📂 {cat} ({len(items)} 篇)")
        for item in items:
            print(
                f"  · {item['document_id']} "
                f"[{item.get('model', '')} / {item.get('doc_type', '')}] "
                f"— {item.get('chunk_count', 0)} 片段"
            )
    print(f"\n分类结果已保存至 data/document_catalog.json")


if __name__ == "__main__":
    main()
