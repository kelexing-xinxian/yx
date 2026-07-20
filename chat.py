#!/usr/bin/env python3
"""CLI search interface for the hardware manual RAG knowledge base."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import ensure_dirs  # noqa: E402

ensure_dirs()

from src.rag.retriever import RAGRetriever  # noqa: E402


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Hardware Manual RAG CLI Search")
    parser.add_argument("--question", "-q", type=str, help="Single search query")
    parser.add_argument("--top-k", type=int, default=5, help="Number of retrieved chunks")
    parser.add_argument("--doc-id", type=str, action="append", help="Limit search to document ID(s)")
    parser.add_argument("--list-docs", action="store_true", help="List indexed documents")
    args = parser.parse_args()

    retriever = RAGRetriever()

    if args.list_docs:
        docs = retriever.list_documents()
        if not docs:
            print("暂无已入库文档。")
            return
        print(f"已入库文档（{len(docs)}）：")
        for doc in docs:
            print(f"  - {doc['document_id']} ({doc['chunk_count']} 片段) source={doc['source']}")
        return

    stats = retriever.get_stats()
    print(f"知识库：{stats['document_count']} 个文档 · {stats['chunk_count']} 个片段")
    print("-" * 50)

    if args.question:
        _run_search(retriever, args.question, args.top_k, args.doc_id)
        return

    print("进入交互检索模式，输入 quit 退出。\n")
    while True:
        try:
            question = input("检索：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("再见！")
            break

        _run_search(retriever, question, args.top_k, args.doc_id)
        print()


def _run_search(
    retriever: RAGRetriever,
    question: str,
    top_k: int,
    document_ids: list[str] | None,
) -> None:
    chunks = retriever.retrieve(question, top_k=top_k, document_ids=document_ids)
    if not chunks:
        print("未找到相关内容。")
        return

    print(f"\n共 {len(chunks)} 条结果：\n")
    for i, chunk in enumerate(chunks, 1):
        print(f"[{i}] 相似度 {chunk.get('score', 0):.4f}")
        print(f"    文档：{chunk.get('document_id', 'N/A')}")
        print(f"    章节：{chunk.get('heading_path', 'N/A')}")
        content = chunk.get("content", "")
        preview = content[:240] + "..." if len(content) > 240 else content
        print(f"    内容：{preview}")
        print("-" * 50)


if __name__ == "__main__":
    main()
