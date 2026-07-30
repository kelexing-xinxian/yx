"""知识库图片索引（方案A2）：图片元数据向量化与检索。

- 输入：每张图片的 caption（图片标题 + 所在章节 heading_path + 关键词）
- 向量化：复用已有的 BGE Embedder（中文语义强）
- 存储：Milvus 独立 collection 或 用本地 JSONL + NumPy 向量（小数据集更稳定）
- 检索：query → encode → cosine 相似度 top-k

索引文件位置：
- metadata: KB_IMAGES_METADATA_FILE (settings配置，jsonl每行一张图）
- collection name: KB_IMAGES_COLLECTION
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config.settings import (
    BGE_DIM,
    KB_IMAGES_COLLECTION,
    KB_IMAGES_METADATA_FILE,
    KB_IMAGES_DIR,
    MILVUS_INDEX_TYPE,
    MILVUS_IVF_NLIST,
    MILVUS_METRIC_TYPE,
    USE_KB_IMAGE_INDEX,
    ensure_dirs,
)
from src.embedding.bge_embedder import BGEEmbedder
from src.vector_store.milvus_store import MilvusStore

logger = logging.getLogger(__name__)


@dataclass
class KBImageRecord:
    image_id: str           # = doc_id + "_" + seq
    doc_id: str             # 文档ID
    page: int               # PDF页码 (可选，-1 表示未知)
    seq: int                # 文档内图片序号
    image_path: str         # 绝对路径
    caption: str            # 标题/描述（提取自图片附近文字）
    heading_path: str       # 所属章节层级（如 "1 产品介绍 > 1.2 产品配件"）
    keywords: list[str]     # 关键词（文档标题+描述中提取）
    doc_title: str = ""     # 文档标题（用于溯源角标）

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "doc_id": self.doc_id,
            "page": self.page,
            "seq": self.seq,
            "image_path": self.image_path,
            "caption": self.caption,
            "heading_path": self.heading_path,
            "keywords": self.keywords,
            "doc_title": self.doc_title,
        }

    def to_index_text(self) -> str:
        """图片元数据拼接为向量化文本（BGE中文最佳实践）。"""
        parts = []
        if self.doc_title:
            parts.append(f"文档《{self.doc_title}》")
        if self.heading_path:
            parts.append(f"章节 {self.heading_path}")
        if self.caption:
            parts.append(f"图片说明 {self.caption}")
        if self.keywords:
            parts.append(f"关键词 {' '.join(self.keywords)}")
        return "，".join(parts)


class KBImageIndex:
    """知识库图片向量化检索。"""

    def __init__(
        self,
        embedder: BGEEmbedder | None = None,
        milvus: MilvusStore | None = None,
        metadata_file: Path | None = None,
    ) -> None:
        ensure_dirs()
        self.embedder = embedder or BGEEmbedder()
        self.metadata_file = Path(metadata_file or KB_IMAGES_METADATA_FILE)
        self.metadata_file.parent.mkdir(parents=True, exist_ok=True)
        KB_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        # Milvus: 单独实例，collection = KB_IMAGES_COLLECTION
        self.store = milvus or MilvusStore(collection_name=KB_IMAGES_COLLECTION)
        self._records_cache: dict[str, KBImageRecord] | None = None

    # ---- 元数据文件读写 ----
    def load_metadata(self) -> list[KBImageRecord]:
        if not self.metadata_file.exists():
            return []
        records: list[KBImageRecord] = []
        with open(self.metadata_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    records.append(KBImageRecord(
                        image_id=obj["image_id"],
                        doc_id=obj.get("doc_id", ""),
                        page=int(obj.get("page", -1)),
                        seq=int(obj.get("seq", 0)),
                        image_path=obj["image_path"],
                        caption=obj.get("caption", ""),
                        heading_path=obj.get("heading_path", ""),
                        keywords=list(obj.get("keywords", []) or []),
                        doc_title=obj.get("doc_title", ""),
                    ))
                except Exception as e:
                    logger.warning("Skip invalid metadata line: %s", e)
        self._records_cache = {r.image_id: r for r in records}
        return records

    def append_records(self, records: list[KBImageRecord]) -> None:
        self.metadata_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.metadata_file, "a", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r.to_metadata_dict(), ensure_ascii=False) + "\n")
        # invalidate cache
        self._records_cache = None

    def count_metadata(self) -> int:
        if self.metadata_file.exists():
            return sum(1 for _ in open(self.metadata_file, "r", encoding="utf-8") if _.strip())
        return 0

    # ---- 构建索引 ----
    def is_indexed(self) -> bool:
        try:
            return self.store.connect().has_collection(self.store.collection_name) and self.store.count() > 0
        except Exception:
            return False

    def build_index(self, *, force_rebuild: bool = False) -> tuple[int, int]:
        """从 metadata_file.jsonl 构建Milvus索引。

        Returns: (metadata_records_count, inserted_into_milvus)
        """
        if not USE_KB_IMAGE_INDEX:
            logger.info("USE_KB_IMAGE_INDEX=False，跳过知识库图片索引构建。")
            return 0, 0

        records = self.load_metadata()
        if not records:
            logger.warning("没有任何知识库图片元数据，索引构建返回空。")
            return 0, 0

        client = self.store.connect()
        has_col = client.has_collection(self.store.collection_name)
        if force_rebuild and has_col:
            client.drop_collection(self.store.collection_name)
            has_col = False
        if not has_col:
            from pymilvus import DataType
            schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
            schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=128)
            schema.add_field(field_name="document_id", datatype=DataType.VARCHAR, max_length=128)
            schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
            schema.add_field(field_name="heading_path", datatype=DataType.VARCHAR, max_length=1024)
            schema.add_field(field_name="doc_title", datatype=DataType.VARCHAR, max_length=512)
            schema.add_field(field_name="chunk_index", datatype=DataType.INT64)
            schema.add_field(field_name="embedding", datatype=DataType.FLOAT_VECTOR, dim=self.store.dim)
            idx = client.prepare_index_params()
            idx_kwargs: dict[str, Any] = {
                "field_name": "embedding",
                "index_type": self.store.index_type,
                "metric_type": self.store.metric_type,
            }
            if self.store.index_type == "IVF_FLAT":
                idx_kwargs["params"] = {"nlist": MILVUS_IVF_NLIST}
            elif self.store.index_type == "HNSW":
                idx_kwargs["params"] = {"M": 16, "efConstruction": 200}
            idx.add_index(**idx_kwargs)
            client.create_collection(
                collection_name=self.store.collection_name,
                schema=schema,
                index_params=idx,
            )
        # 去重：只插入不在索引中的 image_id
        existing_ids: set[str] = set()
        try:
            if client.has_collection(self.store.collection_name):
                client.load_collection(self.store.collection_name)
                existing = client.query(
                    collection_name=self.store.collection_name,
                    filter="id != ''",
                    output_fields=["id"],
                )
                existing_ids = {row["id"] for row in existing}
        except Exception:
            existing_ids = set()

        to_insert: list[KBImageRecord] = [r for r in records if r.image_id not in existing_ids]
        if not to_insert:
            logger.info("没有新的知识库图片需要索引。已存在 %d 条", len(records))
            return len(records), 0

        texts = [r.to_index_text() for r in to_insert]
        logger.info("开始编码 %d 张知识库图片的元数据向量 ...", len(to_insert))
        embeddings = self.embedder.encode_documents(texts)
        emb_list = embeddings.tolist()

        milvus_records = []
        for r, vec in zip(to_insert, emb_list):
            milvus_records.append({
                "id": r.image_id,
                "document_id": r.doc_id,
                "content": r.caption,
                "heading_path": r.heading_path,
                "doc_title": r.doc_title,
                "chunk_index": r.seq,
                "embedding": vec,
            })

        inserted = 0
        batch_size = 100
        for i in range(0, len(milvus_records), batch_size):
            batch = milvus_records[i : i + batch_size]
            client.insert(collection_name=self.store.collection_name, data=batch)
            inserted += len(batch)
        logger.info("KB图片索引构建完成：总元数据%d，新增Milvus %d 条", len(records), inserted)
        return len(records), inserted

    def ensure_index_ready(self) -> None:
        """UI / 启动时调用：确保索引可用，懒构建。"""
        if not USE_KB_IMAGE_INDEX:
            return
        if self.is_indexed():
            return
        if self.count_metadata() > 0:
            self.build_index(force_rebuild=False)

    # ---- 检索 ----
    def search_images(
        self,
        query: str,
        *,
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """按query在知识库图片中语义搜索。

        返回 dict 与 retrieval_agent._search_knowledge_base 对齐：
        {path, doc_id, doc_title, heading, caption, score, origin="kb", rank, keywords, page}
        """
        if not USE_KB_IMAGE_INDEX:
            return []
        self.ensure_index_ready()
        if not self.is_indexed():
            return []
        if not query.strip():
            return []

        q_vec = self.embedder.encode_queries([query])[0].tolist()
        try:
            results = self.store.search(q_vec, top_k=top_k * 2, document_ids=document_ids)
        except Exception as e:
            logger.warning("KB图片索引搜索失败: %s", e)
            return []

        records_by_id = self._records_cache
        if records_by_id is None:
            self.load_metadata()
            records_by_id = self._records_cache or {}

        output: list[dict[str, Any]] = []
        for hit in results:
            image_id = hit.get("id") or hit.get("chunk_id") or ""
            rec = records_by_id.get(image_id) if image_id else None
            if rec is None:
                # 未命中本地元数据：用 Milvus 返回值构造（至少有 caption）
                if not Path(hit.get("image_path", "") or "/not/exist").exists():
                    continue
                path = hit.get("image_path", "")
                rec_dict = {
                    "path": path,
                    "doc_id": hit.get("document_id", ""),
                    "doc_title": hit.get("doc_title", ""),
                    "heading": hit.get("heading_path", ""),
                    "caption": hit.get("content", ""),
                    "score": float(hit.get("relevance_score", hit.get("score", 0.0)) or 0.0),
                    "origin": "kb",
                    "rank": 1,
                    "keywords": [],
                    "page": -1,
                    "image_id": image_id,
                }
            else:
                rec_dict = {
                    "path": rec.image_path,
                    "doc_id": rec.doc_id,
                    "doc_title": rec.doc_title,
                    "heading": rec.heading_path,
                    "caption": rec.caption,
                    "score": float(hit.get("relevance_score", hit.get("score", 0.0)) or 0.0),
                    "origin": "kb",
                    "rank": 1,
                    "keywords": list(rec.keywords),
                    "page": rec.page,
                    "image_id": rec.image_id,
                }
            # 过滤：文件路径必须真的存在
            if rec_dict["path"] and Path(rec_dict["path"]).exists():
                output.append(rec_dict)
        output.sort(key=lambda x: x["score"], reverse=True)
        return output[:top_k]


# ---- 全局单例：便于其他模块导入复用 ----
_global_kb_image_index: KBImageIndex | None = None


def get_kb_image_index() -> KBImageIndex:
    global _global_kb_image_index
    if _global_kb_image_index is None:
        _global_kb_image_index = KBImageIndex()
    return _global_kb_image_index
