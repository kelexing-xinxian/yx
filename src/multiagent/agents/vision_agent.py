"""Vision Agent — 方案D：三类来源优先级 + 相关性阈值0.5过滤 + 语义锚打标 + OCR双引擎.

三类来源优先级（方案D3）：
  1. KB知识库图片（最可信，来自文档内的权威图解）
  2. Web图搜已下载到本地的图片（url下载落地local_path）
  3. 用户上传图片（用户意图强，但可能信息不全）

每张图片做：
  D1: 语义锚打标（anchor_section, anchor_keywords, anchor_question_match）
  D2: 相关性阈值 0.5 过滤（严格筛选，避免图片不匹配主题，解决之前配图错误问题）
  D4: OCR双引擎（百度OCR → pytesseract懒加载 → DeepSeek伪VL描述）
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from config.settings import COMPLETENESS_IMAGE_THRESHOLD

from src.llm.deepseek_client import get_deepseek_client
from src.multiagent.state import MultiAgentState
from src.multiagent.tools.ocr_tool import (
    image_describe,
    image_relevance_check,
    ocr_recognize,
)

logger = logging.getLogger(__name__)


def _local_path_of(img: dict[str, Any]) -> str:
    """返回图片在本地磁盘的路径，若不存在返回空串。"""
    p = img.get("local_path") or img.get("path") or ""
    if p and Path(p).exists():
        return str(p)
    return ""


class VisionAgent:
    """Vision expert: OCR recognition, image understanding, relevance filtering."""

    def __init__(self, deepseek_client=None):
        self._client = deepseek_client

    @property
    def client(self):
        if self._client is None:
            try:
                self._client = get_deepseek_client()
            except Exception:
                self._client = None
        return self._client

    def execute(self, state: MultiAgentState) -> MultiAgentState:
        """Execute vision analysis: KB_images → web_images → user_images（优先级顺序。"""
        question = state.get("user_question", "")

        collected: list[dict[str, Any]] = []

        # D3: 按优先级处理三大来源
        # 1) 知识库图片（来源最可信）
        kb_images = list(state.get("kb_images", []) or [])
        for rec in kb_images:
            processed = self._process_single_image(rec, question, source_priority=1, origin="kb")
            if processed is not None:
                collected.append(processed)

        # 2) 网络图搜图片（已下载落地本地的优先使用local_path
        web_images = list(state.get("web_images", []) or [])
        for rec in web_images:
            processed = self._process_single_image(rec, question, source_priority=2, origin="web")
            if processed is not None:
                collected.append(processed)

        # 3) 用户上传图片（OCR + describe必须跑
        user_images = list(state.get("user_images", []) or [])
        for img_path in user_images:
            rec = {"path": img_path, "title": "用户上传图片", "caption": "", "score": 1.0}
            processed = self._process_single_image(rec, question, source_priority=3, origin="user")
            if processed is not None:
                collected.append(processed)

        # D2: 过滤 score < 0.5，同时保证至少保留1张（如果有任何的话
        threshold = COMPLETENESS_IMAGE_THRESHOLD
        passed = [x for x in collected if x["relevance_score"] >= threshold]
        if not passed and collected:
            passed = [collected[0]]  # 兜底：至少保留最高相关性的那张
        passed.sort(
            key=lambda x: (
                -x["source_priority"],           # 优先级高的靠前
                -x["relevance_score"],            # 同优先级下相关性高的靠前
            )
        )

        # D1: 生成语义锚（anchor map）
        anchor_map: dict[str, dict[str, str]] = {}
        for p in passed:
            anchor_map[p["_key"]] = {
                "anchor_section": p["anchor_section"],
                "anchor_keywords": " ".join(p["anchor_keywords"]),
                "anchor_question_match": str(p["anchor_question_match"]),
            }
        state["image_anchor_map"] = anchor_map

        # 写出OCR和描述到state的兼容字段
        ocr_results: dict[str, Any] = dict(state.get("ocr_results", {}) or {})
        image_descriptions: dict[str, str] = dict(state.get("image_descriptions", {}) or {})
        for p in passed:
            local = p.get("local_path") or p.get("path") or ""
            if local:
                if p.get("ocr"):
                    ocr_results[local] = {
                        "success": True,
                        "words": p["ocr"].split("\n"),
                        "full_text": p["ocr"],
                        "engine": p["ocr_engine"],
                    }
                if p.get("visual_description"):
                    image_descriptions[local] = p["visual_description"]
        state["ocr_results"] = ocr_results
        state["image_descriptions"] = image_descriptions

        # relevant_images：给内容专家使用，字段对齐content/UI使用的结构
        relevant_out = []
        for rank, p in enumerate(passed, 1):
            local = p.get("local_path") or p.get("path") or ""
            relevant_out.append({
                "rank": rank,
                "local_path": local,
                "path": local,                        # 兼容旧字段名
                "url": p.get("url", "") or "",
                "origin": p.get("origin", ""),
                "title": p.get("title", "") or "",
                "caption": p.get("caption", "") or "",
                "heading": p.get("heading", "") or "",
                "doc_title": p.get("doc_title", "") or "",
                "score": p["relevance_score"],
                "relevance_score": p["relevance_score"],
                "anchor_section": p["anchor_section"],
                "anchor_keywords": p["anchor_keywords"],
                "ocr": p.get("ocr", "") or "",
                "visual_description": p.get("visual_description", "") or "",
            })
        state["relevant_images"] = relevant_out

        state["current_phase"] = "vision_done"
        state["trace"].append({
            "tool": "vision_agent",
            "input": f"kb={len(kb_images)}, web={len(web_images)}, user={len(user_images)}",
            "output": (
                f"passed={len(relevant_out)}/{len(collected)}, "
                f"threshold={threshold}, "
                f"origins_kb_web_user={sum(1 for x in relevant_out if x['origin']=='kb')}/"
                f"{sum(1 for x in relevant_out if x['origin']=='web')}/"
                f"{sum(1 for x in relevant_out if x['origin']=='user')}"
            ),
        })

        logger.info(
            "VisionAgent done: collected=%d passed_threshold=%d kb=%d web=%d user=%d",
            len(collected), len(relevant_out),
            sum(1 for x in relevant_out if x["origin"] == "kb"),
            sum(1 for x in relevant_out if x["origin"] == "web"),
            sum(1 for x in relevant_out if x["origin"] == "user"),
        )
        return state

    # ==============================
    def _process_single_image(
        self,
        rec: dict[str, Any],
        question: str,
        *,
        source_priority: int,
        origin: str,
    ) -> dict[str, Any] | None:
        """D1+D2+D4：处理单张图片，返回结构化记录或None（被过滤）。"""
        local = _local_path_of(rec)
        url = rec.get("url") or rec.get("thumb") or rec.get("image_url") or ""
        title = (
            rec.get("title")
            or rec.get("caption")
            or rec.get("doc_title")
            or ""
        )
        caption = rec.get("caption", "") or ""
        heading = rec.get("heading") or rec.get("heading_path") or ""
        doc_title = rec.get("doc_title", "") or ""

        # 网络图片未下载成功：不丢弃（但local_path留空，OCR跳过）
        if origin == "web" and not local:
            # 允许保留URL，但跳过OCR
            pass

        # D4: OCR双引擎 + 伪VL描述（仅在本地有图片文件时执行）
        ocr_text = ""
        ocr_engine = "none"
        visual_desc = ""
        if local and Path(local).exists():
            try:
                ocr_r = ocr_recognize(local)
                if ocr_r and ocr_r.get("success"):
                    ocr_text = ocr_r.get("full_text", "") or ""
                    ocr_engine = ocr_r.get("engine", "unknown")
                visual_desc = image_describe(local, question=question) or ""
            except Exception as e:
                logger.warning("OCR/describe failed for %s: %s", local, e)

        # D2: 相关性评分（标题+caption+OCR文字+描述 匹配 question）
        img_info_for_check = {
            "title": title,
            "caption": f"{caption} {heading} {doc_title}",
            "description": f"{ocr_text} {visual_desc}",
        }
        try:
            heuristic_score = image_relevance_check(img_info_for_check, question)
        except Exception:
            heuristic_score = 0.4
        # 如果有 kb_score 或 score 字段，融合（KB图片一般带relevance_score字段
        rec_score = float(rec.get("relevance_score") or rec.get("score") or 0.0)
        relevance_score = round(max(heuristic_score, rec_score * 0.9), 3)
        if origin == "user":
            relevance_score = max(relevance_score, 0.9)  # 用户上传强制视为相关

        # D1: 语义锚（给内容专家"在此段落插入此图"的精确位置hint）
        anchor_section, anchor_keywords, anchor_question_match = self._gen_semantic_anchor(
            question=question,
            heading=heading,
            title=title,
            caption=caption,
            ocr_text=ocr_text,
            visual_desc=visual_desc,
        )

        key = url or local or f"img_{id(rec)}"
        return {
            "_key": key,
            "source_priority": source_priority,
            "origin": origin,
            "url": url,
            "local_path": local,
            "path": local,
            "title": title,
            "caption": caption,
            "heading": heading,
            "doc_title": doc_title,
            "relevance_score": relevance_score,
            "ocr": ocr_text,
            "ocr_engine": ocr_engine,
            "visual_description": visual_desc,
            "anchor_section": anchor_section,
            "anchor_keywords": anchor_keywords,
            "anchor_question_match": anchor_question_match,
        }

    def _gen_semantic_anchor(
        self,
        *,
        question: str,
        heading: str,
        title: str,
        caption: str,
        ocr_text: str,
        visual_desc: str,
    ) -> tuple[str, list[str], float]:
        """为一张图片生成精确的语义锚点（段落锚、关键词锚、与问句匹配度锚）。

        Returns: (anchor_section, anchor_keywords, anchor_question_match)
        """
        # Heuristic版锚点（无需LLM，90%的场景足够；若后续需要更强锚可换LLM）
        section = heading or title or "（通用配图）"
        section = section[:60]
        kw_pool = f"{heading} {title} {caption} {ocr_text}"
        # 简单关键词：2~10字的中文词抽取，去重
        import re as _re
        kws = _re.findall(r"[\u4e00-\u9fa5A-Za-z0-9\-]{2,15}", kw_pool)
        seen = set()
        keywords: list[str] = []
        for k in kws:
            if k in seen:
                continue
            seen.add(k)
            keywords.append(k)
            if len(keywords) >= 8:
                break
        # 匹配度：问句词在kw_pool里出现的比例
        q_words = set(_re.findall(r"[\u4e00-\u9fa5A-Za-z0-9]{2,}", question))
        if q_words:
            pool_lower = kw_pool.lower()
            match_cnt = sum(1 for w in q_words if w.lower() in pool_lower)
            match_score = round(match_cnt / len(q_words), 3)
        else:
            match_score = 0.4
        # visual_desc 作为补充：如果描述中出现了问句的词，拉高
        if visual_desc and q_words:
            vd_lower = visual_desc.lower()
            bonus = sum(0.05 for w in q_words if w.lower() in vd_lower)
            match_score = round(min(match_score + bonus, 1.0), 3)
        return section, keywords, match_score
