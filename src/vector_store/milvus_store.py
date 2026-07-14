"""Milvus vector store supporting Zilliz Cloud and local Milvus Lite."""

from __future__ import annotations

import logging
from typing import Any

from pymilvus import DataType, MilvusClient

from config.settings import (
    BGE_DIM,
    MILVUS_COLLECTION,
    MILVUS_LITE_PATH,
    MILVUS_TOKEN,
    MILVUS_URI,
    USE_MILVUS_LITE,
)

logger = logging.getLogger(__name__)


class MilvusStore:
    """Vector store backed by Milvus Lite (local) or Zilliz Cloud."""

    def __init__(
        self,
        uri: str | None = None,
        token: str | None = None,
        collection_name: str | None = None,
        dim: int = BGE_DIM,
        lite_path: str | None = None,
    ) -> None:
        self.collection_name = collection_name or MILVUS_COLLECTION
        self.dim = dim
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

    def connect(self) -> MilvusClient:
        """Connect to Milvus."""
        if self._client is not None:
            return self._client

        if self._connect_token:
            self._client = MilvusClient(uri=self._connect_uri, token=self._connect_token)
        else:
            self._client = MilvusClient(self._connect_uri)

        logger.info("Connected to Milvus at %s", self._connect_uri)
        return self._client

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
        index_type = "FLAT" if USE_MILVUS_LITE else "AUTOINDEX"
        index_params.add_index(
            field_name="embedding",
            index_type=index_type,
            metric_type="COSINE",
        )

        client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )
        logger.info("Created collection '%s' with dim=%d", self.collection_name, self.dim)

    def insert_chunks(self, chunks: list[dict[str, Any]], embeddings: list[list[float]]) -> int:
        """Insert chunks and their embeddings into Milvus."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return 0

        self.create_collection_if_not_exists()
        client = self.connect()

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

        client.insert(collection_name=self.collection_name, data=records)
        logger.info("Inserted %d chunks into Milvus", len(chunks))
        return len(chunks)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        output_fields: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Search for similar chunks by query vector."""
        client = self.connect()
        fields = output_fields or ["content", "source", "heading_path", "document_id", "chunk_index"]

        results = client.search(
            collection_name=self.collection_name,
            data=[query_vector],
            limit=top_k,
            output_fields=fields,
        )

        hits: list[dict[str, Any]] = []
        for hit in results[0]:
            item = {"id": hit["id"], "distance": hit["distance"], "score": hit["distance"]}
            entity = hit.get("entity", {})
            for field in fields:
                item[field] = entity.get(field)
            hits.append(item)

        return hits

    def count(self) -> int:
        """Return number of entities in collection."""
        client = self.connect()
        if not client.has_collection(self.collection_name):
            return 0
        stats = client.get_collection_stats(self.collection_name)
        return int(stats.get("row_count", 0))
