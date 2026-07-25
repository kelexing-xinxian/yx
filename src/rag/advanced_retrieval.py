"""Advanced RAG retrieval techniques.
Implements: HyDE, Query Rewriting, Multi-Query Expansion, Candidate Re-ranking.
All techniques work without an LLM — pure embedding + rule-based approaches.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Any

import numpy as np

from src.embedding.bge_embedder import BGEEmbedder
from src.vector_store.milvus_store import MilvusStore

logger = logging.getLogger(__name__)

try:
    from config.settings import (
        RERANK_CANDIDATE_MULTIPLIER,
        RERANK_MIN_SCORE,
        RERANK_POOL_MAX,
        RERANK_SCORE_ALPHA,
    )
except ImportError:
    RERANK_CANDIDATE_MULTIPLIER = 4
    RERANK_POOL_MAX = 30
    RERANK_SCORE_ALPHA = 0.7
    RERANK_MIN_SCORE = 0.35


def _retrieval_top_k(top_k: int, rerank: bool) -> int:
    if not rerank:
        return top_k
    return min(max(top_k * RERANK_CANDIDATE_MULTIPLIER, top_k + 3), RERANK_POOL_MAX)

# ─── Chinese stop words ─────────────────────────────────────────────
_CHINESE_STOP_WORDS: set[str] = {
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一",
    "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着",
    "没有", "看", "好", "自己", "这", "他", "她", "它", "们", "那", "些",
    "吗", "啊", "呢", "吧", "呀", "哦", "嗯", "哈", "啦", "哟", "嘛",
    "什么", "怎么", "如何", "哪个", "哪些", "为什么", "怎样", "啥",
    "请", "能", "可以", "需要", "应该", "必须", "可能", "会", "要",
    "把", "被", "让", "给", "对", "从", "向", "在", "到", "于", "比",
    "与", "和", "同", "跟", "及", "以及", "或", "或者", "还是",
    "但", "但是", "可是", "然而", "却", "不过", "虽然", "尽管",
    "因为", "所以", "因此", "于是", "从而", "以致", "以便",
    "如果", "假如", "要是", "若", "否则", "不然",
    "不仅", "不但", "而且", "并且", "甚至", "何况",
    "已经", "正在", "曾经", "将要", "即将",
    "非常", "很", "太", "极", "十分", "特别",
    "这", "那", "这个", "那个", "这些", "那些",
    "来", "去", "做", "弄", "搞", "干",
    "想", "觉得", "认为", "以为", "希望",
    "知道", "了解", "明白", "清楚",
    "请问", "请教", "求助",
}

# ─── Technical term expansion map ───────────────────────────────────
_TECH_TERMS: dict[str, list[str]] = {
    "充电": ["充电", "电池", "电源", "供电"],
    "WiFi": ["WiFi", "无线网络", "无线", "网络连接", "联网"],
    "蓝牙": ["蓝牙", "Bluetooth", "无线连接"],
    "重置": ["重置", "恢复出厂设置", "复位", "重启", "初始化"],
    "固件": ["固件", "Firmware", "系统更新", "升级"],
    "按键": ["按键", "按钮", "开关", "旋钮", "触摸"],
    "指示灯": ["指示灯", "LED", "灯", "状态灯", "信号灯"],
    "故障": ["故障", "错误", "异常", "问题", "无法", "不工作"],
    "连接": ["连接", "配对", "绑定", "链接", "接入"],
    "设置": ["设置", "配置", "调整", "设定", "调节"],
    "安装": ["安装", "组装", "装配", "放置", "固定"],
    "安全": ["安全", "注意", "警告", "危险", "禁止"],
    "清洁": ["清洁", "清洗", "擦拭", "保养", "维护"],
    "存储": ["存储", "保存", "内存", "SD卡", "U盘"],
    "显示": ["显示", "屏幕", "界面", "画面", "菜单"],
    "声音": ["声音", "音频", "音量", "喇叭", "扬声器"],
    "电源": ["电源", "开关", "电池", "供电", "适配器"],
    "温度": ["温度", "过热", "散热", "高温", "低温"],
    "防水": ["防水", "防尘", "防护", "IP等级"],
    "保修": ["保修", "售后", "维修", "退换", "质保"],
}


def _segment_simple(text: str) -> list[str]:
    """Simple Chinese word segmentation using maximum matching."""
    tokens: list[str] = []
    i = 0
    max_len = 4
    while i < len(text):
        matched = False
        for end in range(min(i + max_len, len(text)), i, -1):
            word = text[i:end]
            if word in _CHINESE_STOP_WORDS or word in _TECH_TERMS:
                tokens.append(word)
                i = end
                matched = True
                break
        if not matched:
            tokens.append(text[i])
            i += 1
    return tokens


def _remove_stop_words(text: str) -> str:
    """Remove Chinese stop words from text."""
    tokens = _segment_simple(text)
    filtered = [t for t in tokens if t not in _CHINESE_STOP_WORDS and t.strip()]
    return "".join(filtered)


# ====================================================================
#  1. HyDE — Hypothetical Document Embeddings
# ====================================================================

# Template-based hypothetical document generators for common query types
_HYDE_TEMPLATES: list[str] = [
    # Template 1: how-to / operation
    "{query}的操作方法如下：首先，找到设备上的相关功能区域。然后，按照说明书的指引进行操作。请参考产品说明书中的相关章节以获取详细信息。",
    # Template 2: troubleshooting
    "当遇到{query}的问题时，请按以下步骤排查：第一步，检查设备是否正常通电。第二步，确认相关设置是否正确。第三步，如问题仍然存在，请参考说明书中的故障排除部分。",
    # Template 3: specification
    "关于{query}的技术规格说明如下：该功能是设备的标准配置之一。具体参数和使用条件请参考产品说明书的技术规格章节。",
    # Template 4: feature description
    "本设备支持{query}功能。该功能的设计目的是为用户提供更便捷的使用体验。使用时请注意按照说明书中的安全注意事项操作。",
    # Template 5: safety / warning
    "关于{query}的安全注意事项：请务必在使用前仔细阅读相关说明。不正确的操作可能导致设备损坏或人身伤害。请严格按照说明书的要求操作。",
]


def hyde_generate_hypothetical(query: str) -> list[str]:
    """Generate hypothetical documents from a query using templates.

    Since no LLM is available, we use domain-specific templates to create
    pseudo-document paragraphs that mimic real manual content.
    """
    candidates: list[str] = []
    for template in _HYDE_TEMPLATES:
        candidates.append(template.format(query=query))
    # Also use the raw query itself as a document (no query instruction prefix)
    candidates.append(f"说明书内容：{query}。请参考产品使用手册的相关章节。")
    return candidates


def hyde_retrieve(
    query: str,
    embedder: BGEEmbedder,
    store: MilvusStore,
    top_k: int = 5,
    document_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """HyDE retrieval: generate hypothetical docs, embed as documents, search."""
    hypo_docs = hyde_generate_hypothetical(query)
    # Encode hypothetical docs as *documents* (no query prefix)
    hypo_embeddings = embedder.encode_documents(hypo_docs)

    # Average the hypothetical document embeddings
    avg_embedding = hypo_embeddings.mean(axis=0).tolist()

    # Search with the HyDE embedding
    results = store.search(avg_embedding, top_k=top_k, document_ids=document_ids)
    logger.info("HyDE retrieved %d chunks for: %s", len(results), query[:50])
    return results


# ====================================================================
#  2. Query Rewriting
# ====================================================================

def rewrite_query(query: str) -> str:
    """Rewrite a Chinese query for better retrieval.

    Strategies:
    1. Remove stop words
    2. Expand technical terms
    3. Add BGE-style retrieval instruction prefix
    4. Normalize whitespace and punctuation
    """
    original = query.strip()

    # Remove stop words
    cleaned = _remove_stop_words(original)

    # If cleaning removed too much, keep original
    if len(cleaned) < 2:
        cleaned = original

    # Expand technical terms: add synonyms in parentheses
    expanded_terms: list[str] = []
    for term, synonyms in _TECH_TERMS.items():
        if term in cleaned:
            extra = [s for s in synonyms if s != term and s not in cleaned]
            if extra:
                expanded_terms.extend(extra)

    if expanded_terms:
        # Deduplicate and limit
        seen: set[str] = set()
        unique_extra: list[str] = []
        for t in expanded_terms:
            if t not in seen:
                seen.add(t)
                unique_extra.append(t)
        rewritten = cleaned + " " + " ".join(unique_extra[:5])
    else:
        rewritten = cleaned

    logger.info("Query rewritten: '%s' -> '%s'", original, rewritten)
    return rewritten


# ====================================================================
#  3. Multi-Query Expansion
# ====================================================================

def _generate_query_variants(query: str) -> list[str]:
    """Generate multiple query variants for multi-query expansion."""
    variants: list[str] = []
    original = query.strip()

    # Variant 1: Original query
    variants.append(original)

    # Variant 2: Remove stop words (keyword-focused)
    kw = _remove_stop_words(original)
    if kw and kw != original and len(kw) >= 2:
        variants.append(kw)

    # Variant 3: Add technical term expansion
    expanded = rewrite_query(original)
    if expanded != original and expanded != kw:
        variants.append(expanded)

    # Variant 4: Question to statement transformation
    question_words = ["如何", "怎么", "怎样", "为什么", "啥", "什么", "哪些", "哪个"]
    for qw in question_words:
        if qw in original:
            variants.append(original.replace(qw, "").strip())
            break

    # Variant 5: Add "说明书" / "手册" context
    context_keywords = ["说明书", "手册", "指南", "说明"]
    if not any(kw in original for kw in context_keywords):
        variants.append(f"{original} 说明书 手册")

    # Deduplicate and limit
    seen: set[str] = set()
    unique: list[str] = []
    for v in variants:
        vn = v.strip()
        if vn and vn not in seen and len(vn) >= 2:
            seen.add(vn)
            unique.append(vn)

    logger.info("Generated %d query variants for: '%s'", len(unique), original)
    return unique[:5]  # max 5 variants


def _reciprocal_rank_fusion(
    all_results: list[list[dict[str, Any]]],
    k: int = 60,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Merge multiple ranked result lists using Reciprocal Rank Fusion (RRF).

    RRF score = sum(1 / (k + rank_i)) for each document across all result lists.
    """
    rrf_scores: dict[str, tuple[float, dict[str, Any]]] = {}

    for result_list in all_results:
        for rank, item in enumerate(result_list, 1):
            item_id = item["id"]
            if item_id not in rrf_scores:
                rrf_scores[item_id] = (0.0, item)
            score = rrf_scores[item_id][0]
            rrf_scores[item_id] = (score + 1.0 / (k + rank), item)

    # Sort by RRF score descending and take top_k
    sorted_items = sorted(rrf_scores.values(), key=lambda x: x[0], reverse=True)[:top_k]

    merged: list[dict[str, Any]] = []
    if sorted_items:
        max_score = max(score for score, _ in sorted_items)
        for score, item in sorted_items:
            out = dict(item)
            if max_score > 0:
                out["score"] = score / max_score
            else:
                out["score"] = score
            out["rrf_score"] = round(score, 4)
            merged.append(out)

    logger.info("RRF merged %d results from %d query lists", len(merged), len(all_results))
    return merged


def multi_query_retrieve(
    query: str,
    embedder: BGEEmbedder,
    store: MilvusStore,
    top_k: int = 5,
    document_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Multi-Query Expansion: generate variants, retrieve each, merge via RRF."""
    variants = _generate_query_variants(query)
    all_results: list[list[dict[str, Any]]] = []

    query_vecs = embedder.encode_queries(variants)
    for variant, query_vec in zip(variants, query_vecs):
        results = store.search(query_vec.tolist(), top_k=top_k * 2, document_ids=document_ids)
        all_results.append(results)

    merged = _reciprocal_rank_fusion(all_results, k=60, top_k=top_k)
    logger.info(
        "Multi-Query retrieved %d chunks (from %d variants) for: %s",
        len(merged), len(variants), query[:50],
    )
    return merged


# ====================================================================
#  4. Candidate Re-ranking
# ====================================================================

def _cosine_similarity(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    query_norm = np.linalg.norm(query_vec)
    doc_norms = np.linalg.norm(doc_matrix, axis=1)
    return np.dot(doc_matrix, query_vec) / (doc_norms * query_norm + 1e-10)


def _normalize_scores(scores: list[float]) -> list[float]:
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi <= lo:
        return [1.0 for _ in scores]
    return [(s - lo) / (hi - lo) for s in scores]


def apply_relevance_scores(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach normalized relevance_score (0–1) to each chunk."""
    if not items:
        return items
    scores = [float(c.get("score", 0)) for c in items]
    normalized = _normalize_scores(scores)
    enriched: list[dict[str, Any]] = []
    for candidate, rel in zip(items, normalized):
        out = dict(candidate)
        out["relevance_score"] = round(rel, 4)
        enriched.append(out)
    return enriched


def filter_by_relevance_threshold(
    items: list[dict[str, Any]],
    min_score: float,
    top_k: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop low-relevance chunks; always keep at least one if any exist."""
    meta: dict[str, Any] = {
        "min_score": min_score,
        "input_count": len(items),
        "filtered_count": 0,
    }
    if not items:
        return [], meta

    enriched = apply_relevance_scores(items)
    kept = [c for c in enriched if c.get("relevance_score", 0) >= min_score]
    if not kept and enriched:
        kept = [max(enriched, key=lambda c: c.get("relevance_score", 0))]

    if top_k:
        kept = kept[:top_k]

    meta["filtered_count"] = len(items) - len(kept)
    meta["returned_count"] = len(kept)
    return kept, meta


def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    embedder: BGEEmbedder,
    top_k: int | None = None,
    store: MilvusStore | None = None,
    score_alpha: float = 0.7,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Re-rank candidates with stored embeddings when possible.

    Optimizations:
    1. Reuse Milvus-stored embeddings instead of re-encoding full text
    2. Fuse initial retrieval score with re-rank score for stability
    3. Return metadata for UI diagnostics
    """
    metadata: dict[str, Any] = {
        "candidate_count": len(candidates),
        "method": "none",
        "score_alpha": score_alpha,
    }
    if not candidates:
        return [], metadata

    query_vec = embedder.encode_queries([query])[0]
    chunk_ids = [c.get("id") for c in candidates if c.get("id")]
    stored_embeddings = store.get_embeddings_by_ids(chunk_ids) if store else {}

    doc_matrix: list[np.ndarray] = []
    fallback_indices: list[int] = []
    fallback_texts: list[str] = []

    for i, candidate in enumerate(candidates):
        chunk_id = candidate.get("id")
        embedding = stored_embeddings.get(chunk_id) if chunk_id else None
        if embedding is not None:
            doc_matrix.append(np.asarray(embedding, dtype=np.float32))
        else:
            doc_matrix.append(np.zeros(embedder.dimension, dtype=np.float32))
            fallback_indices.append(i)
            fallback_texts.append(candidate.get("content", ""))

    if fallback_indices:
        fallback_embeddings = embedder.encode_documents(fallback_texts)
        for idx, emb in zip(fallback_indices, fallback_embeddings):
            doc_matrix[idx] = np.asarray(emb, dtype=np.float32)

    metadata["method"] = (
        "embedding_reuse" if len(stored_embeddings) == len(candidates) else
        "hybrid" if stored_embeddings else
        "text_encode"
    )
    metadata["embedding_hits"] = len(stored_embeddings)

    similarities = _cosine_similarity(query_vec, np.vstack(doc_matrix))
    original_scores = [float(c.get("score", 0)) for c in candidates]
    normalized_original = _normalize_scores(original_scores)

    ranked: list[tuple[float, dict[str, Any]]] = []
    for i, candidate in enumerate(candidates):
        rerank_score = float(similarities[i])
        fused_score = score_alpha * rerank_score + (1 - score_alpha) * normalized_original[i]
        item = dict(candidate)
        item["original_score"] = original_scores[i]
        item["rerank_score"] = round(rerank_score, 4)
        item["score"] = round(fused_score, 4)
        item["reranked"] = True
        ranked.append((fused_score, item))

    ranked.sort(key=lambda x: x[0], reverse=True)

    result_k = top_k if top_k else len(candidates)
    pre_filter = [item for _, item in ranked[: max(result_k, len(ranked))]]
    results, filter_meta = filter_by_relevance_threshold(pre_filter, RERANK_MIN_SCORE, top_k=result_k)
    metadata["returned_count"] = len(results)
    metadata["threshold"] = filter_meta
    logger.info(
        "Re-ranked %d -> %d candidates (method=%s, filtered=%d) for: %s",
        len(candidates),
        len(results),
        metadata["method"],
        filter_meta.get("filtered_count", 0),
        query[:50],
    )
    return results, metadata


# ====================================================================
#  5. Combined: Advanced Retrieval Pipeline
# ====================================================================

def advanced_retrieve(
    query: str,
    embedder: BGEEmbedder,
    store: MilvusStore,
    strategy: str = "standard",
    top_k: int = 5,
    document_ids: list[str] | None = None,
    rerank: bool = False,
) -> dict[str, Any]:
    """Run the specified retrieval strategy and return results with metadata.

    Args:
        query: User query string.
        embedder: BGE embedder instance.
        store: Milvus store instance.
        strategy: One of "standard", "hyde", "rewrite", "multi_query".
        top_k: Number of results to return.
        document_ids: Optional list of document IDs to filter by.
        rerank: Whether to apply re-ranking after retrieval.

    Returns:
        Dict with keys: "results" (list[dict]), "strategy" (str), "metadata" (dict).
    """
    metadata: dict[str, Any] = {
        "strategy": strategy,
        "original_query": query,
        "executed_query": query,
        "reranked": rerank,
    }

    retrieval_k = _retrieval_top_k(top_k, rerank)

    if strategy == "standard":
        query_vec = embedder.encode_queries([query])[0].tolist()
        results = store.search(query_vec, top_k=retrieval_k, document_ids=document_ids)

    elif strategy == "hyde":
        results = hyde_retrieve(query, embedder, store, top_k=retrieval_k, document_ids=document_ids)
        metadata["executed_query"] = f"HyDE(hypothetical_docs) for: {query}"

    elif strategy == "rewrite":
        rewritten = rewrite_query(query)
        metadata["executed_query"] = rewritten
        query_vec = embedder.encode_queries([rewritten])[0].tolist()
        results = store.search(query_vec, top_k=retrieval_k, document_ids=document_ids)

    elif strategy == "multi_query":
        results = multi_query_retrieve(query, embedder, store, top_k=retrieval_k, document_ids=document_ids)
        metadata["executed_query"] = f"MultiQuery({len(_generate_query_variants(query))} variants)"

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    if rerank and results:
        results, rerank_meta = rerank_candidates(
            query,
            results,
            embedder,
            top_k=top_k,
            store=store,
            score_alpha=RERANK_SCORE_ALPHA,
        )
        rerank_meta["retrieval_pool"] = retrieval_k
        metadata["reranked"] = True
        metadata["rerank"] = rerank_meta

    return {"results": results, "strategy": strategy, "metadata": metadata}