#!/usr/bin/env python3
"""RAG knowledge base builder: MinerU -> Smart Chunking -> BGE -> Milvus."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path
from urllib.parse import urlparse

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (  # noqa: E402
    DATA_CHUNKS_DIR,
    DATA_MARKDOWN_DIR,
    DATA_RAW_DIR,
    ensure_dirs,
)
from src.document_parser.mineru_client import MinerUClient, MinerUError  # noqa: E402
from src.embedding.bge_embedder import BGEEmbedder  # noqa: E402
from src.text_splitter.smart_splitter import SmartSplitter  # noqa: E402
from src.vector_store.milvus_store import MilvusStore  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Fix Windows console encoding for Chinese output
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _document_id_from_source(source: str) -> str:
    """Derive a stable document ID from URL or file path."""
    if source.startswith("http://") or source.startswith("https://"):
        path = urlparse(source).path
        name = Path(path).stem or "document"
    else:
        name = Path(source).stem
    return name.replace(" ", "_")


def build_from_url(url: str, document_id: str | None = None) -> None:
    """Build knowledge base from a PDF URL."""
    ensure_dirs()
    doc_id = document_id or _document_id_from_source(url)
    output_dir = DATA_MARKDOWN_DIR / doc_id

    logger.info("Step 1/4: Converting document to Markdown via MinerU...")
    mineru = MinerUClient()
    md_path = mineru.parse_url_to_markdown(url, output_dir)

    _process_markdown(md_path, doc_id, source=url)


def build_from_file(file_path: str, document_id: str | None = None) -> None:
    """Build knowledge base from a local file."""
    ensure_dirs()
    src = Path(file_path)
    if not src.exists():
        raise FileNotFoundError(f"File not found: {src}")

    doc_id = document_id or _document_id_from_source(str(src))
    raw_copy = DATA_RAW_DIR / src.name
    if not raw_copy.exists():
        shutil.copy2(src, raw_copy)

    output_dir = DATA_MARKDOWN_DIR / doc_id
    logger.info("Step 1/4: Uploading and converting file via MinerU...")
    mineru = MinerUClient()
    md_path = mineru.parse_file_to_markdown(src, output_dir)

    _process_markdown(md_path, doc_id, source=src.name)


def build_from_markdown(md_path: str, document_id: str | None = None, source: str | None = None) -> None:
    """Build knowledge base from an existing Markdown file (skip MinerU)."""
    ensure_dirs()
    path = Path(md_path)
    if not path.exists():
        raise FileNotFoundError(f"Markdown file not found: {path}")

    doc_id = document_id or path.stem
    _process_markdown(path, doc_id, source=source or path.name)


def _process_markdown(md_path: Path, document_id: str, source: str) -> None:
    """Run chunking, embedding, and Milvus insertion."""
    logger.info("Step 2/4: Smart chunking...")
    splitter = SmartSplitter()
    chunks = splitter.split_file(md_path, document_id=document_id, source=source)
    chunk_dicts = [c.to_dict() for c in chunks]

    chunks_path = DATA_CHUNKS_DIR / f"{document_id}_chunks.json"
    splitter.save_chunks(chunks, chunks_path)

    if not chunks:
        logger.warning("No chunks produced. Aborting embedding and storage.")
        return

    logger.info("Step 3/4: Generating embeddings with BGE...")
    embedder = BGEEmbedder()
    texts = [c["content"] for c in chunk_dicts]
    embeddings = embedder.encode_documents(texts)
    embedding_lists = embeddings.tolist()

    logger.info("Step 4/4: Storing vectors in Milvus...")
    store = MilvusStore()
    store.create_collection_if_not_exists()
    inserted = store.insert_chunks(chunk_dicts, embedding_lists)

    logger.info("Done! Inserted %d chunks. Total entities: %d", inserted, store.count())


def search_knowledge(query: str, top_k: int = 5) -> None:
    """Search the knowledge base with a natural language query."""
    logger.info("Searching for: %s", query)
    embedder = BGEEmbedder()
    query_vec = embedder.encode_queries([query])[0].tolist()

    store = MilvusStore()
    results = store.search(query_vec, top_k=top_k)

    if not results:
        print("No results found.")
        return

    print(f"\nTop {len(results)} results for: {query}\n")
    print("-" * 60)
    for i, hit in enumerate(results, 1):
        print(f"[{i}] Score: {hit['score']:.4f}")
        print(f"    Source: {hit.get('source', 'N/A')}")
        print(f"    Heading: {hit.get('heading_path', 'N/A')}")
        content = hit.get("content", "")
        preview = content[:200] + "..." if len(content) > 200 else content
        print(f"    Content: {preview}")
        print("-" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG Knowledge Base Builder")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--url", type=str, help="PDF/document URL to parse via MinerU")
    group.add_argument("--file", type=str, help="Local PDF/document file path")
    group.add_argument("--markdown", type=str, help="Existing Markdown file (skip MinerU)")
    group.add_argument("--search", type=str, help="Search query against knowledge base")

    parser.add_argument("--doc-id", type=str, help="Custom document ID")
    parser.add_argument("--top-k", type=int, default=5, help="Number of search results")

    args = parser.parse_args()

    try:
        if args.search:
            search_knowledge(args.search, top_k=args.top_k)
        elif args.url:
            build_from_url(args.url, document_id=args.doc_id)
        elif args.file:
            build_from_file(args.file, document_id=args.doc_id)
        elif args.markdown:
            build_from_markdown(args.markdown, document_id=args.doc_id)
    except (MinerUError, FileNotFoundError, ValueError) as e:
        logger.error("Error: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
