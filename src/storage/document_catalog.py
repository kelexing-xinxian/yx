"""Document catalog: auto-classify and group knowledge-base documents."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from config.settings import BASE_DIR

logger = logging.getLogger(__name__)

CATALOG_PATH = BASE_DIR / "data" / "document_catalog.json"

# category -> display order
CATEGORY_ORDER = ["智能办公本", "蓝牙耳机", "测试数据", "其他"]

DOC_TYPE_KEYWORDS: list[tuple[str, str]] = [
    ("用户评价", "用户评价"),
    ("评价报告", "用户评价"),
    ("评价汇总", "用户评价"),
    ("使用手册", "使用手册"),
    ("产品说明书", "产品说明书"),
    ("产品说明", "产品说明"),
    ("说明书", "产品说明书"),
    ("manual", "使用手册"),
]


def infer_document_meta(document_id: str, chunk_count: int = 0) -> dict[str, Any]:
    """Infer category metadata from document_id naming conventions."""
    doc_id = document_id.strip()
    lower = doc_id.lower()

    doc_type = "通用文档"
    for keyword, dtype in DOC_TYPE_KEYWORDS:
        if keyword in doc_id:
            doc_type = dtype
            break

    brand = "科大讯飞" if "科大讯飞" in doc_id or "讯飞" in doc_id else "其他"

    if "test_device" in lower or doc_id.startswith("test_"):
        return {
            "document_id": doc_id,
            "category": "测试数据",
            "product_line": "测试设备",
            "model": "test",
            "doc_type": "测试文档",
            "brand": brand,
            "tags": ["测试"],
            "chunk_count": chunk_count,
        }

    if re.search(r"\bT2\b|t2_manual", doc_id, re.I):
        return {
            "document_id": doc_id,
            "category": "智能办公本",
            "product_line": "T2 系列",
            "model": "T2",
            "doc_type": doc_type if doc_type != "通用文档" else "使用手册",
            "brand": "科大讯飞",
            "tags": ["办公本", "T2"],
            "chunk_count": chunk_count,
        }

    if "Air3" in doc_id or "air3" in lower:
        return {
            "document_id": doc_id,
            "category": "智能办公本",
            "product_line": "Air3 系列",
            "model": "Air3",
            "doc_type": doc_type,
            "brand": "科大讯飞",
            "tags": ["办公本", "Air3"],
            "chunk_count": chunk_count,
        }

    if "X5" in doc_id or "x5" in lower:
        return {
            "document_id": doc_id,
            "category": "智能办公本",
            "product_line": "X5 Pro 系列",
            "model": "X5 Pro",
            "doc_type": doc_type if doc_type != "通用文档" else "产品说明",
            "brand": "科大讯飞",
            "tags": ["办公本", "X5 Pro"],
            "chunk_count": chunk_count,
        }

    if "Air2" in doc_id or "air2" in lower:
        product = "蓝牙耳机" if "耳机" in doc_id else "智能配件"
        return {
            "document_id": doc_id,
            "category": "蓝牙耳机" if "耳机" in doc_id else "其他",
            "product_line": "Air2 系列",
            "model": "Air2",
            "doc_type": doc_type,
            "brand": "科大讯飞",
            "tags": ["耳机", "Air2"] if "耳机" in doc_id else ["Air2"],
            "chunk_count": chunk_count,
        }

    return {
        "document_id": doc_id,
        "category": "其他",
        "product_line": "未分类",
        "model": "未知",
        "doc_type": doc_type,
        "brand": brand,
        "tags": [],
        "chunk_count": chunk_count,
    }


class DocumentCatalog:
    """Persist and query document classification metadata."""

    def __init__(self, catalog_path: Path | None = None) -> None:
        self.path = catalog_path or CATALOG_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._entries: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self._entries = {}
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._entries = data.get("documents", data) if isinstance(data, dict) else {}
        except Exception as e:
            logger.warning("Failed to load catalog: %s", e)
            self._entries = {}

    def save(self) -> None:
        payload = {
            "version": 1,
            "documents": self._entries,
        }
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def classify_document(self, document_id: str, chunk_count: int = 0) -> dict[str, Any]:
        meta = infer_document_meta(document_id, chunk_count)
        self._entries[document_id] = meta
        self.save()
        return meta

    def sync_from_store(self, documents: list[dict[str, Any]]) -> dict[str, Any]:
        """Classify all documents from Milvus/MySQL list."""
        for doc in documents:
            doc_id = doc["document_id"]
            count = doc.get("chunk_count", 0)
            self._entries[doc_id] = infer_document_meta(doc_id, count)
        self.save()
        return self.summary()

    def get(self, document_id: str) -> dict[str, Any] | None:
        return self._entries.get(document_id)

    def list_all(self) -> list[dict[str, Any]]:
        return sorted(self._entries.values(), key=lambda x: (x.get("category", ""), x.get("document_id", "")))

    def list_categories(self) -> list[str]:
        cats = {e.get("category", "其他") for e in self._entries.values()}
        ordered = [c for c in CATEGORY_ORDER if c in cats]
        ordered.extend(sorted(cats - set(ordered)))
        return ordered

    def get_document_ids_by_category(self, category: str | None) -> list[str] | None:
        if not category or category == "全部":
            return None
        return [
            e["document_id"]
            for e in self._entries.values()
            if e.get("category") == category
        ]

    def get_test_document_ids(self) -> list[str]:
        return [
            e["document_id"]
            for e in self._entries.values()
            if e.get("category") == "测试数据"
        ]

    def summary(self) -> dict[str, Any]:
        by_category: dict[str, list[dict[str, Any]]] = {}
        total_chunks = 0
        for entry in self._entries.values():
            cat = entry.get("category", "其他")
            by_category.setdefault(cat, []).append(entry)
            total_chunks += entry.get("chunk_count", 0)
        return {
            "document_count": len(self._entries),
            "chunk_count": total_chunks,
            "categories": by_category,
            "category_count": len(by_category),
        }

    def format_html(self) -> str:
        summary = self.summary()
        if not self._entries:
            return '<p class="empty-hint">暂无文档，请先入库后点击「自动归类」。</p>'

        cards = (
            f'<div class="stat-grid">'
            f'<div class="stat-item"><div class="stat-num">{summary["document_count"]}</div>'
            f'<div class="stat-label">文档总数</div></div>'
            f'<div class="stat-item"><div class="stat-num">{summary["category_count"]}</div>'
            f'<div class="stat-label">分类数</div></div>'
            f'<div class="stat-item"><div class="stat-num">{summary["chunk_count"]}</div>'
            f'<div class="stat-label">知识片段</div></div>'
            f"</div>"
        )

        sections: list[str] = []
        for cat in self.list_categories():
            docs = summary["categories"].get(cat, [])
            if not docs:
                continue
            chunk_sum = sum(d.get("chunk_count", 0) for d in docs)
            rows = "".join(
                f'<div class="catalog-doc-row">'
                f'<div class="catalog-doc-title">{_escape(doc["document_id"])}</div>'
                f'<div class="catalog-doc-tags">'
                f'<span class="catalog-tag">{_escape(doc.get("model", ""))}</span>'
                f'<span class="catalog-tag tag-type">{_escape(doc.get("doc_type", ""))}</span>'
                f'<span class="catalog-tag tag-chunks">{doc.get("chunk_count", 0)} 片段</span>'
                f"</div></div>"
                for doc in docs
            )
            sections.append(
                f'<div class="catalog-section">'
                f'<div class="catalog-section-header">'
                f'<h4>{_escape(cat)}</h4>'
                f'<span class="catalog-section-meta">{len(docs)} 篇 · {chunk_sum} 片段</span>'
                f"</div>"
                f'<div class="catalog-doc-list">{rows}</div>'
                f"</div>"
            )

        return cards + "".join(sections)

    def format_sections_html(self) -> str:
        """Return only categorized document sections (no stat cards)."""
        summary = self.summary()
        if not self._entries:
            return '<p class="empty-hint">暂无归类文档。</p>'

        sections: list[str] = []
        for cat in self.list_categories():
            docs = summary["categories"].get(cat, [])
            if not docs:
                continue
            chunk_sum = sum(d.get("chunk_count", 0) for d in docs)
            rows = "".join(
                f'<div class="catalog-doc-row">'
                f'<div class="catalog-doc-title">{_escape(doc["document_id"])}</div>'
                f'<div class="catalog-doc-tags">'
                f'<span class="catalog-tag">{_escape(doc.get("model", ""))}</span>'
                f'<span class="catalog-tag tag-type">{_escape(doc.get("doc_type", ""))}</span>'
                f'<span class="catalog-tag tag-chunks">{doc.get("chunk_count", 0)} 片段</span>'
                f"</div></div>"
                for doc in docs
            )
            sections.append(
                f'<div class="catalog-section">'
                f'<div class="catalog-section-header">'
                f'<h4>{_escape(cat)}</h4>'
                f'<span class="catalog-section-meta">{len(docs)} 篇 · {chunk_sum} 片段</span>'
                f"</div>"
                f'<div class="catalog-doc-list">{rows}</div>'
                f"</div>"
            )
        return "".join(sections)


def _escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
