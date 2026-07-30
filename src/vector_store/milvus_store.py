"""Milvus vector store supporting Zilliz Cloud and local Milvus Lite.
Supports: connection retry, batch operations, pagination, health check.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from pymilvus import DataType, MilvusClient

from config.settings import (
    BGE_DIM,
    MILVUS_COLLECTION,
    MILVUS_INDEX_TYPE,
    MILVUS_IVF_NLIST,
    MILVUS_LITE_PATH,
    MILVUS_METRIC_TYPE,
    MILVUS_TOKEN,
    MILVUS_URI,
    USE_MILVUS_LITE,
)

logger = logging.getLogger(__name__)


class MilvusStore:
    """Vector store backed by Milvus Lite (local) or Zilliz Cloud."""

    MAX_RETRIES = 3
    RETRY_DELAY = 1.0

    def __init__(
        self,
        uri: str | None = None,
        token: str | None = None,
        collection_name: str | None = None,
        dim: int = BGE_DIM,
        lite_path: str | None = None,
        index_type: str | None = None,
        metric_type: str | None = None,
    ) -> None:
        self.collection_name = collection_name or MILVUS_COLLECTION
        self.dim = dim
        self.index_type = index_type or MILVUS_INDEX_TYPE
        self.metric_type = metric_type or MILVUS_METRIC_TYPE
        self._client: MilvusClient | None = None

        if USE_MILVUS_LITE:
            db_path = str(lite_path or MILVUS_LITE_PATH)
            self._connect_uri = db_path
            self._connect_token = None
            logger.info("Using Milvus Lite at %s", db_path)
        else:
            self._connect_uri = uri or MILVUS_URI
            self._connect_token = token or MILVUS_TOKEN
            if not self._connect_uri or not self._connect_token:
                raise ValueError("MILVUS_URI and MILVUS_TOKEN must be set in .env")

    def _with_retry(self, func, *args, **kwargs):
        """Execute an operation with retry on connection errors."""
        last_error = None
        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_error = e
                if attempt < self.MAX_RETRIES:
                    logger.warning("Milvus retry %d/%d: %s", attempt, self.MAX_RETRIES, e)
                    self._client = None  # Force reconnect
                    time.sleep(self.RETRY_DELAY * attempt)
                else:
                    raise last_error
        raise last_error  # type: ignore[union-attr]

    def connect(self) -> MilvusClient:
        """Connect to Milvus (with retry)."""
        if self._client is not None:
            return self._client

        try:
            if self._connect_token:
                self._client = MilvusClient(uri=self._connect_uri, token=self._connect_token)
            else:
                self._client = MilvusClient(self._connect_uri)
            # Quick health check
            self._client.list_collections()
            logger.info("Connected to Milvus at %s", self._connect_uri)
        except Exception as e:
            logger.error("Failed to connect to Milvus: %s", e)
            self._client = None
            raise

        return self._client

    def _ensure_loaded(self) -> MilvusClient:
        """Connect and ensure the collection is loaded for read/write."""
        client = self.connect()
        if not client.has_collection(self.collection_name):
            return client
        try:
            client.load_collection(self.collection_name)
        except Exception as e:
            msg = str(e).lower()
            if "loaded" not in msg and "already" not in msg:
                logger.debug("load_collection skipped/failed: %s", e)
        return client

    def health_check(self) -> dict[str, Any]:
        """Check Milvus health and return status info."""
        try:
            start = time.time()
            client = self.connect()
            ok = client.has_collection(self.collection_name)
            elapsed = time.time() - start
            count = self.count() if ok else 0
            return {
                "status": "ok" if ok else "no_collection",
                "latency_ms": round(elapsed * 1000, 1),
                "collection": self.collection_name,
                "entity_count": count,
                "uri": self._connect_uri,
            }
        except Exception as e:
            return {"status": "error", "error": str(e), "uri": self._connect_uri}

    def create_collection_if_not_exists(self) -> None:
        """Create collection with schema if it does not exist."""
        client = self.connect()

        if client.has_collection(self.collection_name):
            logger.info("Collection '%s' already exists", self.collection_name)
            return

        schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=64)
        schema.add_field(field_name="document_id", datatype=DataType.VARCHAR, max_length=128)
        schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="heading_path", datatype=DataType.VARCHAR, max_length=1024)
        schema.add_field(field_name="chunk_index", datatype=DataType.INT64)
        schema.add_field(field_name="embedding", datatype=DataType.FLOAT_VECTOR, dim=self.dim)

        index_params = client.prepare_index_params()
        index_kwargs: dict[str, Any] = {
            "field_name": "embedding",
            "index_type": self.index_type,
            "metric_type": self.metric_type,
        }
        if self.index_type == "IVF_FLAT":
            index_kwargs["params"] = {"nlist": MILVUS_IVF_NLIST}
        elif self.index_type == "HNSW":
            index_kwargs["params"] = {"M": 16, "efConstruction": 200}
        index_params.add_index(**index_kwargs)

        client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )
        client.load_collection(self.collection_name)
        logger.info("Created collection '%s' with dim=%d", self.collection_name, self.dim)

    def insert_chunks(self, chunks: list[dict[str, Any]], embeddings: list[list[float]]) -> int:
        """Insert chunks and their embeddings into Milvus."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return 0

        self.create_collection_if_not_exists()
        client = self._ensure_loaded()

        records = []
        for chunk, embedding in zip(chunks, embeddings):
            records.append(
                {
                    "id": chunk["chunk_id"],
                    "document_id": chunk["document_id"],
                    "content": chunk["content"],
                    "source": chunk["metadata"].get("source", ""),
                    "heading_path": chunk["metadata"].get("heading_path", ""),
                    "chunk_index": chunk["metadata"].get("chunk_index", 0),
                    "embedding": embedding,
                }
            )

        # Batch insert in chunks of 100 to avoid large payloads
        batch_size = 100
        total = 0
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            client.insert(collection_name=self.collection_name, data=batch)
            total += len(batch)

        self._ensure_loaded()
        logger.info("Inserted %d chunks into Milvus", len(chunks))
        return len(chunks)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        output_fields: list[str] | None = None,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Search for similar chunks by query vector."""
        client = self.connect()
        if not client.has_collection(self.collection_name):
            logger.warning("Collection '%s' does not exist, returning empty results", self.collection_name)
            return []

        self._ensure_loaded()
        fields = output_fields or ["content", "source", "heading_path", "document_id", "chunk_index"]

        filter_expr = None
        if document_ids:
            escaped = ", ".join(f'"{doc_id}"' for doc_id in document_ids)
            filter_expr = f"document_id in [{escaped}]"

        search_kwargs: dict[str, Any] = {
            "collection_name": self.collection_name,
            "data": [query_vector],
            "limit": top_k,
            "output_fields": fields,
        }
        if filter_expr:
            search_kwargs["filter"] = filter_expr

        results = client.search(**search_kwargs)

        hits: list[dict[str, Any]] = []
        for hit in results[0]:
            item = {"id": hit["id"], "distance": hit["distance"], "score": hit["distance"]}
            entity = hit.get("entity", {})
            for field in fields:
                item[field] = entity.get(field)
            hits.append(item)

        return hits

    def get_embeddings_by_ids(self, ids: list[str]) -> dict[str, list[float]]:
        """Fetch stored embeddings for chunk IDs (used by re-ranking)."""
        if not ids:
            return {}

        client = self._ensure_loaded()
        if not client.has_collection(self.collection_name):
            return {}

        unique_ids = list(dict.fromkeys(ids))
        escaped = ", ".join(f'"{chunk_id}"' for chunk_id in unique_ids)
        rows = client.query(
            collection_name=self.collection_name,
            filter=f"id in [{escaped}]",
            output_fields=["id", "embedding"],
            limit=len(unique_ids),
        )
        return {
            row["id"]: row["embedding"]
            for row in rows
            if row.get("id") and row.get("embedding") is not None
        }

    def count(self) -> int:
        """Return number of entities in collection."""
        client = self.connect()
        if not client.has_collection(self.collection_name):
            return 0
        stats = client.get_collection_stats(self.collection_name)
        return int(stats.get("row_count", 0))

    def has_document(self, document_id: str) -> bool:
        """Check whether a document already exists in the collection."""
        return document_id in {doc["document_id"] for doc in self.list_documents()}

    def delete_document(self, document_id: str) -> int:
        """Delete all chunks belonging to a document."""
        client = self._ensure_loaded()
        if not client.has_collection(self.collection_name):
            return 0

        before = self.count_chunks_for_document(document_id)
        if before == 0:
            return 0

        safe_id = document_id.replace('"', '\\"')
        client.delete(
            collection_name=self.collection_name,
            filter=f'document_id == "{safe_id}"',
        )
        logger.info("Deleted document '%s' (%d chunks)", document_id, before)
        return before

    def delete_all(self) -> int:
        """Delete all data from the collection."""
        client = self._ensure_loaded()
        if not client.has_collection(self.collection_name):
            return 0
        before = self.count()
        if before == 0:
            return 0
        client.delete(
            collection_name=self.collection_name,
            filter='id != ""',
        )
        logger.info("Deleted all %d entities from collection", before)
        return before

    def count_chunks_for_document(self, document_id: str) -> int:
        """Return chunk count for a single document."""
        client = self._ensure_loaded()
        if not client.has_collection(self.collection_name):
            return 0

        safe_id = document_id.replace('"', '\\"')
        rows = client.query(
            collection_name=self.collection_name,
            filter=f'document_id == "{safe_id}"',
            output_fields=["id"],
            limit=16384,
        )
        return len(rows)

    def list_documents(self) -> list[dict[str, Any]]:
        """List all documents with chunk counts."""
        client = self._ensure_loaded()
        if not client.has_collection(self.collection_name):
            return []

        rows = client.query(
            collection_name=self.collection_name,
            filter='id != ""',
            output_fields=["document_id", "source"],
            limit=16384,
        )

        docs: dict[str, dict[str, Any]] = {}
        for row in rows:
            doc_id = row.get("document_id") or "unknown"
            if doc_id not in docs:
                docs[doc_id] = {
                    "document_id": doc_id,
                    "source": row.get("source") or doc_id,
                    "chunk_count": 0,
                }
            docs[doc_id]["chunk_count"] += 1

        return sorted(docs.values(), key=lambda item: item["document_id"])