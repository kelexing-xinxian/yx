#!/usr/bin/env python3
"""RAG Knowledge Base CLI: MinerU -> Smart Chunking -> BGE -> Milvus.
Supports: single/batch file, URL, Markdown, search, health check, stats.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import ensure_dirs  # noqa: E402
from src.document_parser.mineru_client import MinerUError  # noqa: E402
from src.pipeline.ingest import IngestPipeline  # noqa: E402
from src.rag.retriever import RAGRetriever  # noqa: E402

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


def _format_progress(message: str, pct: float) -> None:
    bar_len = 30
    filled = int(bar_len * pct)
    bar = "█" * filled + "░" * (bar_len - filled)
    print(f"\r  {bar} {int(pct * 100):3d}%  {message}", end="", flush=True)
    if pct >= 1.0:
        print()


def search_knowledge(
    query: str,
    top_k: int = 5,
    document_ids: list[str] | None = None,
    json_output: bool = False,
) -> None:
    """Search the knowledge base with a natural language query."""
    logger.info("Searching for: %s", query)
    retriever = RAGRetriever()
    results = retriever.retrieve(query, top_k=top_k, document_ids=document_ids)

    if not results:
        print("未找到相关内容。")
        return

    if json_output:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return

    print(f"\n{'='*60}")
    print(f" 检索结果：{query}")
    print(f" 共 {len(results)} 条\n")
    for i, hit in enumerate(results, 1):
        score = hit["score"]
        bar_len = 20
        filled = int(bar_len * score)
        bar = "▓" * filled + "░" * (bar_len - filled)
        print(f"  [{i}] 相似度 {score:.4f}  {bar}")
        print(f"      文档：{hit.get('document_id', 'N/A')}")
        print(f"      章节：{hit.get('heading_path', 'N/A')}")
        content = hit.get("content", "")
        preview = content[:200] + "..." if len(content) > 200 else content
        print(f"      内容：{preview}")
        print(f"  {'─'*58}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG Knowledge Base CLI")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--url", type=str, help="PDF/document URL to parse via MinerU")
    group.add_argument("--file", type=str, help="Local document file path or directory (batch)")
    group.add_argument("--markdown", type=str, help="Existing Markdown file (skip MinerU)")
    group.add_argument("--search", type=str, help="Search query against knowledge base")
    group.add_argument("--list-docs", action="store_true", help="List indexed documents")
    group.add_argument("--delete-doc", type=str, metavar="DOC_ID", help="Delete a document")
    group.add_argument("--delete-all", action="store_true", help="Delete ALL documents from knowledge base")
    group.add_argument("--stats", action="store_true", help="Show knowledge base statistics")
    group.add_argument("--health", action="store_true", help="Check system health")

    parser.add_argument("--doc-id", type=str, help="Custom document ID")
    parser.add_argument("--top-k", type=int, default=5, help="Number of search results")
    parser.add_argument("--json", action="store_true", help="Output search results as JSON")
    parser.add_argument("--no-replace", action="store_true", help="Skip replacing existing documents")

    args = parser.parse_args()
    ensure_dirs()
    pipeline = IngestPipeline()

    try:
        if args.list_docs:
            docs = pipeline.store.list_documents()
            if not docs:
                print("知识库中暂无文档。")
                return
            total_chunks = sum(d["chunk_count"] for d in docs)
            print(f"已入库文档（{len(docs)} 个，共 {total_chunks} 个片段）：\n")
            for doc in docs:
                print(f"  📄 {doc['document_id']}")
                print(f"    片段数：{doc['chunk_count']}")
                print(f"    来源：{doc['source']}")
                print()
            return

        if args.delete_doc:
            deleted = pipeline.delete_document(args.delete_doc)
            print(f"✅ 已删除文档「{args.delete_doc}」（{deleted} 个片段）")
            return

        if args.delete_all:
            count = pipeline.store.count()
            deleted = pipeline.store.delete_all()
            print(f"✅ 已清空知识库，共删除 {deleted} 个片段")
            return

        if args.stats:
            stats = pipeline.store.count()
            docs = pipeline.store.list_documents()
            doc_count = len(docs)
            avg_chunks = round(stats / doc_count, 1) if doc_count else 0
            print(f"\n📊 知识库统计")
            print(f"  {'─'*40}")
            print(f"  文档数：{doc_count}")
            print(f"  片段数：{stats}")
            print(f"  平均片段/文档：{avg_chunks}")
            print(f"  向量维度：1024")
            print(f"  存储引擎：Milvus Lite")
            print(f"  {'─'*40}\n")
            return

        if args.health:
            from src.vector_store.milvus_store import MilvusStore
            store = MilvusStore()
            h = store.health_check()
            print(f"\n🔍 系统健康检查")
            print(f"  {'─'*40}")
            print(f"  状态：{'✅' if h['status'] == 'ok' else '❌'} {h['status']}")
            print(f"  延迟：{h.get('latency_ms', 'N/A')} ms")
            print(f"  集合：{h.get('collection', 'N/A')}")
            print(f"  实体数：{h.get('entity_count', 0)}")
            print(f"  URI：{h.get('uri', 'N/A')}")
            if h.get("error"):
                print(f"  错误：{h['error']}")
            print(f"  {'─'*40}\n")
            return

        if args.search:
            doc_ids = [args.doc_id] if args.doc_id else None
            search_knowledge(args.search, top_k=args.top_k, document_ids=doc_ids, json_output=args.json)
            return

        # Ingest operations
        replace = not args.no_replace

        if args.url:
            result = pipeline.ingest_url(args.url, document_id=args.doc_id, on_progress=_format_progress)
            logger.info("✅ %s. 知识库总计：%d 片段", result.message, result.total_entities)

        elif args.markdown:
            result = pipeline.ingest_markdown(args.markdown, document_id=args.doc_id, on_progress=_format_progress)
            logger.info("✅ %s. 知识库总计：%d 片段", result.message, result.total_entities)

        elif args.file:
            fpath = Path(args.file)
            if fpath.is_dir():
                # Batch ingest all supported files in directory
                supported = {".pdf", ".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls",
                            ".png", ".jpg", ".jpeg", ".html", ".htm", ".md", ".markdown", ".txt"}
                files = [p for p in sorted(fpath.iterdir()) if p.suffix.lower() in supported]
                if not files:
                    print(f"目录 {fpath} 中无支持的文件格式。")
                    return
                print(f"批量入库 {len(files)} 个文件：\n")
                for i, f in enumerate(files, 1):
                    print(f"  [{i}/{len(files)}] {f.name}")
                    try:
                        result = pipeline.ingest_file(f, document_id=args.doc_id, replace=replace, on_progress=_format_progress)
                        print(f"    ✅ {result.message}")
                    except Exception as e:
                        print(f"    ❌ 失败：{e}")
                    print()
            else:
                result = pipeline.ingest_file(args.file, document_id=args.doc_id, replace=replace, on_progress=_format_progress)
                logger.info("✅ %s. 知识库总计：%d 片段", result.message, result.total_entities)

    except (MinerUError, FileNotFoundError, ValueError) as e:
        logger.error("❌ 错误：%s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()