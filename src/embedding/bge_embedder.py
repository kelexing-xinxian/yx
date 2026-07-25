"""BGE embedding model via ModelScope and FlagEmbedding."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from collections import OrderedDict

from config.settings import (
    BGE_BATCH_SIZE,
    BGE_DIM,
    BGE_MODEL_DIR,
    BGE_MODEL_ID,
    BGE_QUERY_CACHE_SIZE,
    BGE_USE_FP16,
)

logger = logging.getLogger(__name__)


class BGEEmbedder:
    """BGE-large-zh-v1.5 embedder with ModelScope download support."""

    QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

    def __init__(
        self,
        model_id: str | None = None,
        model_dir: Path | None = None,
        batch_size: int | None = None,
        use_fp16: bool | None = None,
    ) -> None:
        self.model_id = model_id or BGE_MODEL_ID
        self.model_dir = model_dir or BGE_MODEL_DIR
        self.batch_size = batch_size or BGE_BATCH_SIZE
        self.use_fp16 = use_fp16 if use_fp16 is not None else BGE_USE_FP16
        self._model = None
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._query_cache_max = max(BGE_QUERY_CACHE_SIZE, 1)

    def _ensure_model_downloaded(self) -> Path:
        """Download model from ModelScope if not present locally."""
        config_file = self.model_dir / "config.json"
        if config_file.exists():
            logger.info("Using local BGE model at %s", self.model_dir)
            return self.model_dir

        logger.info("Downloading BGE model %s from ModelScope...", self.model_id)
        self.model_dir.mkdir(parents=True, exist_ok=True)

        from modelscope import snapshot_download

        snapshot_download(self.model_id, local_dir=str(self.model_dir))
        logger.info("BGE model downloaded to %s", self.model_dir)
        return self.model_dir

    def _load_model(self):
        if self._model is not None:
            return self._model

        model_path = self._ensure_model_downloaded()

        try:
            import torch
            from FlagEmbedding import FlagModel

            device = "cuda" if torch.cuda.is_available() else "cpu"
            use_fp16 = self.use_fp16 and device == "cuda"

            self._model = FlagModel(
                str(model_path),
                query_instruction_for_retrieval=self.QUERY_INSTRUCTION,
                use_fp16=use_fp16,
            )
            logger.info("Loaded BGE model on %s (fp16=%s)", device, use_fp16)
        except ImportError as e:
            raise ImportError(
                "FlagEmbedding and torch are required. Install with: pip install FlagEmbedding torch"
            ) from e

        return self._model

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        """Encode document chunks for storage (no query instruction)."""
        if not texts:
            return np.array([])

        model = self._load_model()
        embeddings = model.encode(texts, batch_size=self.batch_size)
        return np.array(embeddings, dtype=np.float32)

    def _cache_query_vector(self, query: str, vector: np.ndarray) -> None:
        key = query.strip()
        if not key:
            return
        self._query_cache[key] = vector
        self._query_cache.move_to_end(key)
        while len(self._query_cache) > self._query_cache_max:
            self._query_cache.popitem(last=False)

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        """Encode search queries (with BGE retrieval instruction)."""
        if not queries:
            return np.array([])

        cached_rows: list[tuple[int, np.ndarray]] = []
        to_encode: list[tuple[int, str]] = []
        for idx, query in enumerate(queries):
            key = query.strip()
            hit = self._query_cache.get(key) if key else None
            if hit is not None:
                self._query_cache.move_to_end(key)
                cached_rows.append((idx, hit))
            else:
                to_encode.append((idx, query))

        if not to_encode:
            return np.vstack([vector for _, vector in sorted(cached_rows, key=lambda x: x[0])])

        model = self._load_model()
        fresh = model.encode_queries(
            [query for _, query in to_encode],
            batch_size=self.batch_size,
        )
        fresh = np.array(fresh, dtype=np.float32)
        for (idx, query), vector in zip(to_encode, fresh):
            self._cache_query_vector(query, vector)
            cached_rows.append((idx, vector))

        ordered = [vector for _, vector in sorted(cached_rows, key=lambda x: x[0])]
        return np.vstack(ordered)

    @property
    def dimension(self) -> int:
        return BGE_DIM
