"""Retrieval Agent — 方案B：KB图文双通道检索 + missing词强化搜索 + 图片下载落地。

双通道：
  1. KB文字 RAGRetriever 已有
  2. KB图片 KBImageIndex.search_images (新增)

强化搜索（每轮子循环）：
  - 读取 missing_keywords 拼强化query
  - 读取 next_round_extra_queries 并行跑多个query

图片下载落地：
  - 所有 web_images 的图片URL都下载到 WEB_IMAGES_DIR 下本地文件，后续视觉专家/内容专家直接读本地。
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import Any

import requests

from config.settings import WEB_IMAGES_DIR, ensure_dirs

from src.multiagent.state import MultiAgentState
from src.multiagent.tools.baidu_search import baidu_web_search
from src.multiagent.tools.baidu_image_search import baidu_image_search

logger = logging.getLogger(__name__)


def _download_image_to_local(url: str, timeout: int = 15) -> dict[str, Any] | None:
    """下载URL图片到 WEB_IMAGES_DIR/<sha1>.<ext>，返回本地路径信息。

    Returns None 表示下载失败。
    """
    if not url or not url.startswith(("http://", "https://")):
        return None
    ensure_dirs()
    try:
        sha = hashlib.sha1(url.encode("utf-8")).hexdigest()
        url_path = url.split("?")[0]
        ext = Path(url_path).suffix.lower().lstrip(".")
        if ext not in ("png", "jpg", "jpeg", "webp", "gif", "bmp"):
            ext = "png"
        target = WEB_IMAGES_DIR / f"{sha[:16]}.{ext}"
        if target.exists() and target.stat().st_size > 200:
            return {
                "downloaded": True,
                "url": url,
                "local_path": str(target),
                "size_kb": round(target.stat().st_size / 1024, 1),
            }
        WEB_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/126.0 Safari/537.36",
            "Referer": "https://www.baidu.com/",
        }
        resp = requests.get(url, headers=headers, timeout=timeout, stream=True)
        resp.raise_for_status()
        data = resp.content
        if len(data) < 200:
            return None
        with open(target, "wb") as f:
            f.write(data)
        return {
            "downloaded": True,
            "url": url,
            "local_path": str(target),
            "size_kb": round(len(data) / 1024, 1),
        }
    except Exception as e:
        logger.debug("Image download failed %s: %s", url[:60], e)
        return None


class RetrievalAgent:
    """Knowledge retrieval expert: KB search + Baidu web/image search."""

    def __init__(self, retriever=None, kb_image_index=None):
        self._retriever = retriever
        self._kb_image_index = kb_image_index

    @property
    def retriever(self):
        if self._retriever is None:
            from src.rag.retriever import RAGRetriever
            self._retriever = RAGRetriever()
        return self._retriever

    @property
    def kb_image_index(self):
        if self._kb_image_index is None:
            try:
                from src.vector_store.kb_image_index import get_kb_image_index
                self._kb_image_index = get_kb_image_index()
            except Exception as e:
                logger.warning("KBImageIndex 初始化失败，跳过知识库图片检索：%s", e)
                self._kb_image_index = None
        return self._kb_image_index

    # ===== 入口 =====
    def execute(self, state: MultiAgentState) -> MultiAgentState:
        """Execute retrieval: KB text + KB image + optional web/image search.

        每次进入都会 increment iteration_count（用于子循环计数）。
        """
        # 子循环计数器 +1（首次进入：0→1，下一轮 1→2）
        state["iteration_count"] = int(state.get("iteration_count", 0) or 0) + 1
        ensure_dirs()

        question = state.get("user_question", "")
        iteration = int(state.get("iteration_count", 1) or 1)

        # B2: 组装强化查询（missing_keywords + next_round_extra_queries）
        base_queries = [question]
        missing_kw = state.get("missing_keywords", {}) or {}
        all_missing = (
            list(missing_kw.get("text", []) or [])
            + list(missing_kw.get("image", []) or [])
            + list(missing_kw.get("video_script", []) or [])
        )
        if iteration > 1 and all_missing:
            missing_joined = " ".join([x for x in all_missing if x][:8])
            base_queries.append(f"{question} {missing_joined}".strip())
        # C3 给的 3-5 条强化查询短语
        extra_queries = list(state.get("next_round_extra_queries", []) or [])
        if iteration > 1 and extra_queries:
            for eq in extra_queries:
                if eq and eq not in base_queries:
                    base_queries.append(eq)

        # 主query = base_queries[0]
        primary_query = base_queries[0]

        # Step 1: KB文字搜索 + KB图片搜索（双通道并行）
        state = self._search_knowledge_base_text(state, primary_query)
        state = self._search_knowledge_base_images(state, primary_query)

        kb_score = state.get("kb_score", 0.0)
        modalities = state.get("requested_modalities", ["text"]) or ["text"]
        needs_images = "image" in modalities or "video" in modalities

        # Step 2: 是否需要网络搜索（首轮若KB强也可能跳过，但为了图片资料默认跑）
        needs_web = (
            iteration > 1
            or kb_score < 0.5
            or state.get("needs_more_search", False)
            or needs_images  # 需要图片/视频时必跑网络图搜补充
        )

        # 执行网络搜索（对 base_queries 每个query都跑，结果累加合并）
        # 快速失败策略：连续 2 次失败后跳过剩余 query，避免阻塞主流程
        if needs_web:
            unique_web_queries = list(dict.fromkeys(q for q in base_queries[:3] if q))
            web_accum = []
            consecutive_failures = 0
            for q in unique_web_queries:
                ctx = self._web_search_once(q)
                if ctx:
                    web_accum.append(ctx)
                    consecutive_failures = 0
                else:
                    consecutive_failures += 1
                    if consecutive_failures >= 2:
                        logger.warning(
                            "Web search 连续 %d 次失败，跳过剩余 %d 个 query（避免阻塞）",
                            consecutive_failures,
                            len(unique_web_queries) - unique_web_queries.index(q) - 1,
                        )
                        break
            if web_accum:
                merged = "\n\n".join(
                    f"=== 搜索query: {base_queries[i] if i < len(base_queries) else f'补充搜索{i}'} ===\n{c}"
                    for i, c in enumerate(web_accum)
                )
                existing = state.get("web_context", "") or ""
                state["web_context"] = f"{existing}\n\n{merged}".strip() if existing else merged

        # 图片搜索（B1: 双通道 + B2: 多query + B3: 下载落地）
        if needs_images:
            unique_img_queries = list(dict.fromkeys(q for q in base_queries if q))
            web_imgs_all = []
            for q in unique_img_queries:
                try:
                    imgs = baidu_image_search(q, num_results=5)
                except Exception as e:
                    logger.warning("baidu_image_search query=%s 失败: %s", q[:40], e)
                    imgs = []
                for item in imgs:
                    item.setdefault("query", q)
                web_imgs_all.extend(imgs)
            # B3: 下载落地
            downloaded = 0
            for item in web_imgs_all:
                url = item.get("url") or item.get("image_url") or item.get("thumb") or ""
                if not url:
                    continue
                info = _download_image_to_local(url)
                if info:
                    item["local_path"] = info["local_path"]
                    item["downloaded"] = True
                    item["size_kb"] = info["size_kb"]
                    downloaded += 1
                else:
                    item["downloaded"] = False
                item.setdefault("origin", "web")
            # 合并到 state（如果第一轮已有，追加）
            existing_web = list(state.get("web_images", []) or [])
            state["web_images"] = existing_web + web_imgs_all

        state["trace"].append({
            "tool": "retrieval_agent",
            "input": question[:200],
            "output": (
                f"itr={iteration}, kb_score={kb_score:.2f}, "
                f"kb_img={len(state.get('kb_images', []) or [])}, "
                f"web={'yes' if state.get('web_context') else 'no'}, "
                f"web_img_total={len(state.get('web_images', []) or [])}, "
                f"queries={len(base_queries)}"
            ),
        })

        state["current_phase"] = "retrieval_done"
        logger.info(
            "RetrievalAgent done: itr=%d, kb_score=%.2f, kb_images=%d, web_text=%s, web_images_total=%d",
            iteration,
            kb_score,
            len(state.get("kb_images", []) or []),
            bool(state.get("web_context")),
            len(state.get("web_images", []) or []),
        )
        return state

    # ===== 内部方法 =====
    def _web_search_once(self, query: str) -> str:
        try:
            return baidu_web_search(query, num_results=5)
        except Exception as e:
            logger.error("Web search failed for %s: %s", query[:40], e)
            return ""

    def _search_knowledge_base_text(
        self, state: MultiAgentState, query: str
    ) -> MultiAgentState:
        """Search the local knowledge base using existing RAG retriever."""
        try:
            context, chunks = self.retriever.retrieve_and_build_context(
                query.strip(),
                top_k=5,
                strategy="auto",
                rerank=False,
            )
            # 如果 state 已有kb_context（补充搜索轮），append而非覆盖
            existing_ctx = state.get("kb_context", "") or ""
            if existing_ctx:
                state["kb_context"] = f"{existing_ctx}\n\n--- 补充KB检索 ---\n{context}"
                existing_chunks = list(state.get("kb_chunks", []) or [])
                state["kb_chunks"] = existing_chunks + list(chunks or [])
            else:
                state["kb_context"] = context
                state["kb_chunks"] = list(chunks or [])

            if chunks:
                top_score = float(
                    chunks[0].get("relevance_score", chunks[0].get("score", 0)) or 0
                )
                state["kb_score"] = max(state.get("kb_score", 0.0), top_score)
        except Exception as e:
            logger.error("KB text search failed: %s", e)
            if not state.get("kb_context"):
                state["kb_context"] = ""
                state["kb_chunks"] = []
                state["kb_score"] = 0.0
            state["trace"].append({
                "tool": "search_kb_text",
                "input": query[:200],
                "output": f"Error: {e}",
            })

        return state

    def _search_knowledge_base_images(
        self, state: MultiAgentState, query: str
    ) -> MultiAgentState:
        """A1：KB图片索引搜索（独立通道，结果写入 state.kb_images）。"""
        idx = self.kb_image_index
        if idx is None:
            state["kb_images"] = list(state.get("kb_images", []) or [])
            return state
        try:
            idx.ensure_index_ready()
            hits = idx.search_images(query, top_k=5)
        except Exception as e:
            logger.warning("KB图片索引搜索失败: %s", e)
            hits = []
        existing = list(state.get("kb_images", []) or [])
        # 去重：以 image_id 或 path 作为 key
        seen_keys = set()
        for r in existing:
            key = r.get("image_id") or r.get("path") or id(r)
            seen_keys.add(key)
        merged = list(existing)
        for r in hits:
            key = r.get("image_id") or r.get("path")
            if key and key in seen_keys:
                continue
            if key:
                seen_keys.add(key)
            merged.append(r)
        state["kb_images"] = merged
        return state
