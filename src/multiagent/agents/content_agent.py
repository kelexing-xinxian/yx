"""Content Agent — 方案E：规范章节排版 + 三级生图回退 + 分镜视频脚本 + 逐镜moviepy兜底.

E1: 规范章节输出（产品概述 / 核心功能 / 使用步骤 / 注意事项 / 常见问题）
E2: 锚点生图三级回退（1.KB知识库图片 → 2.网络图搜已下载 → 3.AI生成Z-Image/Dashscope）
E3: 决策点4：视频分镜脚本人工确认（video_storyboard_confirmed=True 才实际生成，否则写storyboard到state供UI确认）
E4: 逐镜生成视频 + moviepy多图+音频合成兜底

"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any

from config.settings import (
    COMPLETENESS_IMAGE_THRESHOLD,
    IMAGE_OUTPUT_DIR,
    MULTI_AGENT_ENABLE_IMAGE_GEN,
    MULTI_AGENT_ENABLE_VIDEO_GEN,
    MULTI_AGENT_MAX_GEN_IMAGES,
    MULTI_AGENT_MAX_GEN_VIDEOS,
    VIDEO_OUTPUT_DIR,
    ensure_dirs,
)

from src.llm.deepseek_client import DeepSeekClient, get_deepseek_client
from src.multiagent.state import MultiAgentState
from src.multiagent.tools.chart_gen_tool import generate_chart, generate_chart_from_text
from src.multiagent.tools.image_gen_tool import generate_image
from src.multiagent.tools.video_gen_tool import generate_video

logger = logging.getLogger(__name__)


# =============================================================
# E1: 规范章节 prompt
# =============================================================
ANSWER_STRUCTURE_SYSTEM = """你是硬件产品知识问答专家，回答严格按照以下结构输出，章节标题统一使用Markdown二级标题。

标准输出结构：
## 一、产品概述
产品是什么、定位、适用人群、核心亮点

## 二、核心参数与功能
关键规格参数、核心功能清单、对比差异（若有）

## 三、使用步骤 / 操作指南
分步骤详细描述（使用"1. 2. 3."编号），**每一步请在合适位置标注 `[图片N: 画面描述]` 占位符**，用于后续插图。若需要视频演示请标注`[视频N: 画面描述]`

## 四、注意事项 / 常见问题
使用禁忌、维护保养、常见故障及处理

## 五、总结
3~5句话概括，提炼关键要点

---
补充要求：
1. 严格贴合参考资料内容，不要编造参数或功能
2. 每个二级标题下至少2个段落（或 3+ 个分点），保证回答充实
3. 图片占位符数量：图文结合类问题至少 2 张，纯文字问题可 0 张
4. 视频占位符：若用户提到"视频演示/操作步骤"，请在「三、使用步骤」标注至少 1 个视频占位符
5. 若资料不足请如实写明"资料中未明确XX"，不要编造
"""


class ContentAgent:
    """Content generation expert: text answer, charts, images, formatted output."""

    def __init__(self):
        self.llm_client: DeepSeekClient | None = None

    def _ensure_llm(self) -> DeepSeekClient:
        if self.llm_client is None:
            self.llm_client = DeepSeekClient()
        return self.llm_client

    # ==============================================================
    def execute(self, state: MultiAgentState) -> MultiAgentState:
        """Generate the core content: text answer + optional charts/images."""
        question = state.get("user_question", "")
        kb_context = state.get("kb_context", "") or ""
        web_context = state.get("web_context", "") or ""
        ocr_results = state.get("ocr_results", {}) or {}
        relevant_images = list(state.get("relevant_images", []) or [])
        modalities = list(state.get("requested_modalities", ["text"]) or ["text"])

        ensure_dirs()

        # E1: Step 1 — 规范章节排版文本回答
        state = self._generate_structured_text(state, question, kb_context, web_context, ocr_results, relevant_images)

        # E2: Step 2 — 锚点生图（KB→web已下载→AI生成 三级回退）
        if "image" in modalities and MULTI_AGENT_ENABLE_IMAGE_GEN:
            state = self._resolve_answer_image_placeholders(state)

        # 图表生成
        if "chart" in modalities:
            state = self._generate_charts(state, question, state.get("text_answer", ""))

        # E3/E4: 视频分镜脚本 + 人工确认控制 + 逐镜生成
        if "video" in modalities and MULTI_AGENT_ENABLE_VIDEO_GEN:
            state = self._video_storyboard_and_generate(state)

        # 最终格式化 answer（锚点占位符替换成真实img path标记）
        state = self._format_answer(state)

        state["current_phase"] = "content_done"
        state["trace"].append({
            "tool": "content_agent",
            "input": f"modalities={modalities}",
            "output": (
                f"answer={len(state.get('text_answer', ''))}chars, "
                f"charts={len(state.get('generated_charts', []))}, "
                f"gen_images={len(state.get('generated_images', []))}, "
                f"videos={len(state.get('generated_videos', []))}"
            ),
        })

        logger.info(
            "ContentAgent done: answer=%d chars, charts=%d, generated_images=%d, generated_videos=%d",
            len(state.get("text_answer", "")),
            len(state.get("generated_charts", []) or []),
            len(state.get("generated_images", []) or []),
            len(state.get("generated_videos", []) or []),
        )
        return state

    # ==============================================================
    # E1: 结构化问答
    # ==============================================================
    def _generate_structured_text(
        self,
        state: MultiAgentState,
        question: str,
        kb_context: str,
        web_context: str,
        ocr_results: dict[str, Any],
        relevant_images: list[dict[str, Any]],
    ) -> MultiAgentState:
        """规范章节排版生成回答（含 [图片N] / [视频N] 占位符）。"""
        llm = self._ensure_llm()
        context_parts: list[str] = []

        if kb_context.strip():
            context_parts.append(f"【知识库资料】\n{kb_context[:2500]}")
        if web_context.strip():
            context_parts.append(f"【联网搜索资料】\n{web_context[:2500]}")
        for img_path, ocr in ocr_results.items():
            if ocr.get("success") and ocr.get("full_text"):
                context_parts.append(f"【用户上传图片OCR识别】\n{ocr['full_text']}")
        for img_path, desc in (state.get("image_descriptions", {}) or {}).items():
            if desc:
                context_parts.append(f"【图片描述】\n{desc}")
        if relevant_images:
            img_hint = "、".join(
                f"[{r.get('origin', 'img')}: {r.get('title','')[:20]}]"
                for r in relevant_images[:5]
            )
            context_parts.append(f"【可用图片素材（语义锚已准备好）】\n找到 {len(relevant_images)} 张相关图片：{img_hint}")

        full_context = "\n\n".join(context_parts) if context_parts else "（无可用参考资料）"

        messages: list[dict[str, str]] = [
            {"role": "system", "content": ANSWER_STRUCTURE_SYSTEM},
        ]
        for msg in (state.get("messages", []) or [])[-6:]:
            messages.append(msg)

        user_content = (
            f"参考资料：\n{full_context}\n\n"
            f"用户问题：{question.strip()}\n\n"
            "请根据参考资料严格按照标准结构回答。若资料不足，对应章节请说明「资料中未明确提及」。"
            "若回答中使用了某张可用图片素材，请在对应段落直接标注 [图片N: 对应的锚点章节]，"
            "N从1开始编号；若资料不足以生成视频，请不要标注。"
        )
        messages.append({"role": "user", "content": user_content})

        try:
            from config.settings import AGENT_CHAT_MAX_TOKENS
            answer = llm.chat(messages, max_tokens=AGENT_CHAT_MAX_TOKENS, temperature=0.3)
            state["text_answer"] = answer
        except Exception as e:
            logger.error("Structured answer generation failed: %s", e)
            state["text_answer"] = (
                f"⚠️ 回答生成失败：{e}\n\n"
                "以下是根据检索到的资料整理的信息：\n\n"
                f"{full_context[:2000]}"
            )
        return state

    # ==============================================================
    # E2: 三级生图回退
    # ==============================================================
    def _resolve_answer_image_placeholders(self, state: MultiAgentState) -> MultiAgentState:
        """扫描回答中的「[图片N: 描述]」占位符，三级回退匹配真实图片。

        回退链（D3优先级）：
          1. relevant_images 中 知识库 origin=kb 且 score >= 阈值（最佳锚点匹配）
          2. relevant_images 中 web origin=web 且 downloaded=True 本地有
          3. AI生成一张
        结果：state["generated_images"] 里存最终的本地路径（KB/web的也拷到这个列表，保证下游统一消费）
        同步在 state["_placeholder_map"] 存 N→path 供后续 _format_answer 替换。
        """
        answer = state.get("text_answer", "") or ""
        markers = re.findall(r"\[图片(\d+):\s*([^\]]*)\]", answer)
        if not markers:
            return state

        relevant_images = list(state.get("relevant_images", []) or [])
        kb_pool = [r for r in relevant_images if r.get("origin") == "kb" and (r.get("local_path") or r.get("path"))]
        web_pool = [r for r in relevant_images if r.get("origin") == "web" and r.get("local_path")]
        user_pool = [r for r in relevant_images if r.get("origin") == "user" and r.get("local_path")]

        max_ai = max(1, MULTI_AGENT_MAX_GEN_IMAGES)
        resolved: list[str] = list(state.get("generated_images", []) or [])
        placeholder_map: dict[str, str] = {}  # {"1": path, ...}
        used_paths: set[str] = set(resolved)

        ai_gen_count = 0

        for num_str, desc in markers:
            path_candidate = ""
            # 1) 先尝试锚点精确匹配：章节/关键词 match 度最高的 KB 图片
            best = self._best_anchor_match(kb_pool, desc, exclude=used_paths)
            if best and best["relevance_score"] >= COMPLETENESS_IMAGE_THRESHOLD:
                path_candidate = best["local_path"] or best["path"]
            if not path_candidate:
                # 2) 退而求其次：web_pool 已下载且相关
                best_w = self._best_anchor_match(web_pool, desc, exclude=used_paths)
                if best_w:
                    path_candidate = best_w["local_path"]
            if not path_candidate:
                # 3) 退到用户上传图片（作为示意图）
                best_u = self._best_anchor_match(user_pool, desc, exclude=used_paths)
                if best_u:
                    path_candidate = best_u["local_path"]
            if not path_candidate and ai_gen_count < max_ai:
                # 4) AI 生成（三级回退末端）
                prompt = f"{desc}。产品说明示意图，中文标注，专业规范，清晰干净背景，无多余文字。"
                try:
                    res = generate_image(prompt)
                    if res and res.get("success") and res.get("image_path"):
                        path_candidate = str(res["image_path"])
                        ai_gen_count += 1
                        state["trace"].append({
                            "tool": "generate_image",
                            "input": desc[:100],
                            "output": path_candidate,
                        })
                except Exception as e:
                    logger.warning("AI 生图失败: %s", e)

            if path_candidate and Path(path_candidate).exists():
                if path_candidate not in used_paths:
                    used_paths.add(path_candidate)
                    resolved.append(path_candidate)
                placeholder_map[num_str] = path_candidate
            else:
                # 终极兜底：占位保留空（下游format不会强制替换）
                placeholder_map[num_str] = ""

        state["generated_images"] = resolved
        state["_placeholder_map"] = placeholder_map
        return state

    @staticmethod
    def _best_anchor_match(
        pool: list[dict[str, Any]],
        desc: str,
        *,
        exclude: set[str],
    ) -> dict[str, Any] | None:
        """从pool中找和desc最匹配的（anchor/标题/描述/关键词）。"""
        if not pool:
            return None
        desc_lower = desc.lower()
        desc_words = set(re.findall(r"[\u4e00-\u9fa5A-Za-z0-9]{2,}", desc_lower))
        best: dict[str, Any] | None = None
        best_score = -1.0
        for rec in pool:
            p = rec.get("local_path") or rec.get("path") or ""
            if not p or p in exclude:
                continue
            # 综合：rec.relevance_score + 关键词命中数
            haystack = " ".join([
                rec.get("anchor_section") or "",
                " ".join(rec.get("anchor_keywords") or []),
                rec.get("title") or "",
                rec.get("caption") or "",
                rec.get("heading") or "",
                rec.get("visual_description") or "",
                rec.get("ocr") or "",
            ]).lower()
            hits = sum(1 for w in desc_words if w in haystack)
            base = float(rec.get("relevance_score") or rec.get("score") or 0.0)
            score = base * 0.5 + min(hits / max(len(desc_words), 1), 1.0) * 0.5
            if score > best_score:
                best_score = score
                best = rec
        return best

    # ==============================================================
    # 图表
    # ==============================================================
    def _generate_charts(
        self, state: MultiAgentState, question: str, answer: str
    ) -> MultiAgentState:
        charts: list[str] = list(state.get("generated_charts", []) or [])
        chart_markers = re.findall(r"\[图表(\d+):\s*([^\]]+)\]", answer)
        if not chart_markers:
            if any(kw in question.lower() for kw in ["对比", "比较", "统计", "数据"]):
                result = generate_chart_from_text(answer)
                if result and result.get("success"):
                    charts.append(result["chart_path"])
        else:
            for num, description in chart_markers:
                result = generate_chart_from_text(description)
                if result and result.get("success"):
                    charts.append(result["chart_path"])
                    state["trace"].append({
                        "tool": "generate_chart",
                        "input": description[:200],
                        "output": str(result["chart_path"]),
                    })
        state["generated_charts"] = charts
        return state

    # ==============================================================
    # E3: 视频分镜脚本 + 人工确认控制 + E4 逐镜生成
    # ==============================================================
    def _video_storyboard_and_generate(self, state: MultiAgentState) -> MultiAgentState:
        """决策点4：要人工确认视频脚本 → 分镜写入 video_storyboard，若 video_storyboard_confirmed==True 才实际生成。"""
        answer = state.get("text_answer", "") or ""
        relevant_images = list(state.get("relevant_images", []) or [])
        generated_images = list(state.get("generated_images", []) or [])
        existing_storyboard = state.get("video_storyboard") or {"shots": [], "status": "pending"}
        # 决策点4：是否已人工确认（H3 UI会设置这个字段）。若未确认，不生成实际视频。
        confirmed = bool(state.get("video_storyboard_confirmed", False))
        user_override = state.get("video_storyboard_user_override") or None
        question = state.get("user_question", "") or ""

        # 若脚本尚未生成或 override提供了：调用LLM生成/更新分镜
        if not existing_storyboard.get("shots") or user_override:
            try:
                sb = self._gen_storyboard(
                    question=question,
                    answer=answer,
                    relevant_images=relevant_images,
                    generated_images=generated_images,
                    user_override=user_override,
                )
                state["video_storyboard"] = sb
            except Exception as e:
                logger.warning("视频分镜脚本生成失败: %s", e)
                state["video_storyboard"] = {"shots": [], "status": "error", "error": str(e)}

        if not confirmed:
            # 决策点4：要人工确认 → 设置 status=pending_user_confirm，不生成实际视频
            sb = state["video_storyboard"]
            sb["status"] = "pending_user_confirm"
            state["video_storyboard"] = sb
            logger.info("视频脚本待人工确认（video_storyboard_confirmed=False），暂不生成实际视频。")
            return state

        # 确认通过 → 逐镜生成 + 兜底 moviepy 合成
        sb = state["video_storyboard"]
        sb["status"] = "generating"
        state["video_storyboard"] = sb
        videos = list(state.get("generated_videos", []) or [])
        try:
            final_video = self._generate_video_from_storyboard(
                sb, question=question, relevant_images=relevant_images, generated_images=generated_images
            )
            if final_video and Path(final_video).exists():
                videos.append(final_video)
                sb["status"] = "done"
                sb["final_video"] = final_video
            else:
                sb["status"] = "failed"
        except Exception as e:
            logger.error("视频生成失败: %s", e)
            sb["status"] = "failed"
            sb["error"] = str(e)
        state["generated_videos"] = videos
        state["video_storyboard"] = sb
        return state

    def _gen_storyboard(
        self,
        *,
        question: str,
        answer: str,
        relevant_images: list[dict[str, Any]],
        generated_images: list[str],
        user_override: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """用 chat_json 生成分镜脚本结构。"""
        llm = self._ensure_llm()

        if user_override and user_override.get("shots"):
            # 用户直接提供分镜 → 直接使用
            shots = list(user_override["shots"])
            return {
                "shots": shots,
                "status": "user_override_accepted",
                "n_shots": len(shots),
                "video_duration_sec_total": sum(int(s.get("duration_sec", 3)) for s in shots),
            }

        image_summaries = []
        for i, r in enumerate(relevant_images[:5]):
            image_summaries.append(
                f"  #{i+1} 来源{r.get('origin')} 标题{r.get('title','')[:20]} 章节{r.get('heading')[:20] or r.get('anchor_section')[:20]}"
            )
        images_block = "\n".join(image_summaries) if image_summaries else "  （暂无可直接用的图片，视频将以AI生图逐帧呈现）"

        prompt = (
            f"你是视频脚本师，请基于以下内容，为一个硬件产品演示短视频生成 3~5 个分镜脚本。"
            f"\n\n用户问题：{question}\n\n最终答案正文（节选3000字）：\n{answer[:3000]}"
            f"\n\n已有的可用图片（可直接作为镜头画面素材，优先使用）：\n{images_block}"
            f"\n\n输出严格JSON（不要代码块）：{{"
            f"\"shots\": [{{\"scene_no\": 1, \"title\": \"镜头1名称\", \"description\": \"镜头画面描述（30字）\", \"narration\": \"本镜头旁白（30-60字）\", \"duration_sec\": 3, \"recommended_image_index\": 0或空}},...],"
            f"\"video_duration_sec_total\": 15,"
            f"\"style_note\": \"专业产品演示风，稳镜头，清晰解说\"}}"
        )
        schema = {
            "shots": [{"scene_no": "int", "title": "str", "description": "str", "narration": "str", "duration_sec": "int", "recommended_image_index": "int|null"}],
            "video_duration_sec_total": "int",
            "style_note": "str",
        }
        data = llm.chat_json([{"role": "user", "content": prompt}], temperature=0.3, max_tokens=1200, schema=schema)
        shots = list(data.get("shots") or [])
        if not shots:
            # 兜底：按「概述→操作步骤→总结」自动生成 3 个镜头
            shots = [
                {"scene_no": 1, "title": "产品概述", "description": f"{question}产品整体外观", "narration": f"本节介绍 {question} 的整体定位与亮点。", "duration_sec": 3, "recommended_image_index": 0},
                {"scene_no": 2, "title": "核心使用方法", "description": f"{question}关键操作步骤演示", "narration": "按步骤演示核心功能的使用方法。", "duration_sec": 4, "recommended_image_index": 1},
                {"scene_no": 3, "title": "注意事项与总结", "description": f"{question}注意事项与维护保养提示", "narration": "使用注意事项和常见问题。", "duration_sec": 3, "recommended_image_index": 2},
            ]
        total_dur = sum(int(s.get("duration_sec", 3)) for s in shots)
        return {
            "shots": shots,
            "status": "generated",
            "n_shots": len(shots),
            "video_duration_sec_total": total_dur,
            "style_note": data.get("style_note", "专业产品演示风"),
        }

    def _generate_video_from_storyboard(
        self,
        storyboard: dict[str, Any],
        *,
        question: str,
        relevant_images: list[dict[str, Any]],
        generated_images: list[str],
    ) -> str | None:
        """逐镜头生成或兜底合成。优先调用 API，失败则 moviepy 图片+音频 合成。"""
        shots = list(storyboard.get("shots") or [])
        if not shots:
            return None
        api_ok_count = 0
        per_shot_videos: list[str] = []
        for shot in shots:
            # 优先 DashScope/通义万相 或 ModelScope API
            shot_prompt = f"{shot.get('title', '')}: {shot.get('description', '')} - {question}"
            try:
                res = generate_video(shot_prompt, duration_sec=int(shot.get("duration_sec", 3)))
                if res and res.get("success") and res.get("video_path") and Path(str(res["video_path"])).exists():
                    per_shot_videos.append(str(res["video_path"]))
                    api_ok_count += 1
                    continue
            except Exception as e:
                logger.warning("单镜API视频生成失败，使用moviepy兜底: %s", e)
            # E5: moviepy 兜底合成（用静态图片+简单zoom/静态2秒展示+可选旁白音频）
            local_path = self._moviepy_fallback_for_shot(
                shot,
                question=question,
                relevant_images=relevant_images,
                generated_images=generated_images,
            )
            if local_path:
                per_shot_videos.append(local_path)

        if len(per_shot_videos) == 1:
            return per_shot_videos[0]
        if len(per_shot_videos) > 1:
            merged = self._moviepy_concat_videos(per_shot_videos)
            if merged:
                return merged
        return per_shot_videos[0] if per_shot_videos else None

    # ------------------------------
    # E5: moviepy 兜底 单镜 / 拼接
    # ------------------------------
    def _pick_image_for_shot(
        self,
        shot: dict[str, Any],
        relevant_images: list[dict[str, Any]],
        generated_images: list[str],
    ) -> str | None:
        idx = shot.get("recommended_image_index")
        if isinstance(idx, int) and 0 <= idx < len(relevant_images):
            p = relevant_images[idx].get("local_path") or relevant_images[idx].get("path") or ""
            if p and Path(p).exists():
                return p
        # 否则：relevant_images 找第一个有本地路径的
        for r in relevant_images:
            p = r.get("local_path") or r.get("path") or ""
            if p and Path(p).exists():
                return p
        # 否则 generated_images 第一张
        for p in generated_images:
            if Path(p).exists():
                return p
        return None

    def _moviepy_fallback_for_shot(
        self,
        shot: dict[str, Any],
        *,
        question: str,
        relevant_images: list[dict[str, Any]],
        generated_images: list[str],
    ) -> str | None:
        """moviepy 将图片转为 3s MP4 作为兜底镜头。"""
        img_path = self._pick_image_for_shot(shot, relevant_images, generated_images)
        if not img_path:
            # 如果真的没图片：直接返回空
            return None
        duration_sec = max(2, int(shot.get("duration_sec", 3)))
        VIDEO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        target = VIDEO_OUTPUT_DIR / f"shot_{shot.get('scene_no', int(time.time()))}_{int(time.time()*1000)}.mp4"
        try:
            # 优先用 imageio_ffmpeg 自带的 ffmpeg
            try:
                import imageio_ffmpeg
                ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg_exe = None
            # 使用 moviepy 生成单镜头
            from moviepy import ImageClip, AudioFileClip, CompositeVideoClip, concatenate_videoclips  # type: ignore
            import numpy as np
            try:
                clip = ImageClip(img_path).with_duration(duration_sec).resize((1280, 720))
            except Exception:
                # 宽高比不一致时居中+背景填充
                from PIL import Image
                pil = Image.open(img_path).convert("RGB")
                pil.thumbnail((1280, 720), Image.LANCZOS)
                bg = Image.new("RGB", (1280, 720), (245, 248, 252))  # 浅蓝背景（项目主题色
                bg.paste(pil, ((1280 - pil.size[0]) // 2, (720 - pil.size[1]) // 2))
                tmp_png = IMAGE_OUTPUT_DIR / f"tmp_bg_{int(time.time()*1000)}.png"
                IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                bg.save(tmp_png)
                clip = ImageClip(str(tmp_png)).with_duration(duration_sec)
            # 简单淡入淡出
            try:
                clip = clip.crossfadein(0.3).crossfadeout(0.3)
            except Exception:
                pass
            clip.write_videofile(
                str(target),
                fps=24,
                codec="libx264",
                audio_codec="aac",
                preset="medium",
                ffmpeg_params=["-pix_fmt", "yuv420p"],
                logger=None,
                ffmpeg_executable=ffmpeg_exe,
            )
            clip.close()
            return str(target)
        except Exception as e:
            logger.warning("moviepy 兜底生成单镜视频失败: %s", e)
            return None

    def _moviepy_concat_videos(self, video_paths: list[str]) -> str | None:
        VIDEO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        target = VIDEO_OUTPUT_DIR / f"final_demo_{int(time.time())}.mp4"
        try:
            import imageio_ffmpeg
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_exe = None
        try:
            from moviepy import VideoFileClip, concatenate_videoclips  # type: ignore
            clips = []
            for p in video_paths:
                try:
                    clips.append(VideoFileClip(p))
                except Exception:
                    continue
            if not clips:
                return None
            final = concatenate_videoclips(clips, method="compose")
            final.write_videofile(
                str(target), fps=24, codec="libx264", audio_codec="aac",
                preset="medium", ffmpeg_params=["-pix_fmt", "yuv420p"],
                logger=None, ffmpeg_executable=ffmpeg_exe,
            )
            for c in clips:
                try:
                    c.close()
                except Exception:
                    pass
            final.close()
            return str(target)
        except Exception as e:
            logger.warning("moviepy 拼接视频失败: %s", e)
            return video_paths[0] if video_paths else None

    # ==============================================================
    # 最终格式化：把 [图片N:xxx] / [视频N:xxx] / [图表N:xxx] 替换为最终路径标记
    # ==============================================================
    def _format_answer(self, state: MultiAgentState) -> MultiAgentState:
        text_answer = state.get("text_answer", "") or ""
        generated_images = list(state.get("generated_images", []) or [])
        generated_charts = list(state.get("generated_charts", []) or [])
        generated_videos = list(state.get("generated_videos", []) or [])
        relevant_images = list(state.get("relevant_images", []) or [])

        formatted = text_answer

        placeholder_map: dict[str, str] | None = state.get("_placeholder_map")
        if placeholder_map:
            def _img_repl(m):
                num = m.group(1)
                desc = m.group(2)
                path = placeholder_map.get(num, "")
                if not path:
                    return f"[图片{num}: {desc}]"
                origin_tag = ""
                for r in relevant_images:
                    rp = r.get("local_path") or r.get("path") or ""
                    if rp and Path(rp) == Path(path):
                        origin = r.get("origin") or "ai_gen"
                        origin_tag = f"（来源：{origin}）"
                        break
                return f"[图片{num}: {desc}]{origin_tag} ![本地图片](file:///{path})"
            formatted = re.sub(r"\[图片(\d+):\s*([^\]]*)\]", _img_repl, formatted)

        if generated_charts:
            for i, cp in enumerate(generated_charts, 1):
                marker = f"[图表{i}"
                if marker not in formatted:
                    formatted += f"\n\n[图表{i}: 数据可视化] ![本地图表](file:///{cp})"

        if generated_videos:
            for i, vp in enumerate(generated_videos, 1):
                marker = f"[视频{i}"
                if marker not in formatted:
                    formatted += f"\n\n[视频{i}: 演示视频] 🎬 本地路径: file:///{vp}"

        sources: list[str] = []
        if state.get("kb_context"):
            sources.append("知识库")
        if state.get("web_context"):
            sources.append("联网检索")
        if state.get("ocr_results"):
            sources.append("图片OCR")
        if any(r.get("origin") == "kb" for r in relevant_images):
            sources.append("知识库配图")
        if any(r.get("origin") == "web" for r in relevant_images):
            sources.append("网络图搜配图")
        ai_img_count = len([1 for p in generated_images if not any(
            (r.get("local_path") or r.get("path") or "") == p for r in relevant_images
        )])
        if ai_img_count:
            sources.append(f"AI生成图片×{ai_img_count}")
        if generated_videos:
            sources.append(f"AI生成视频×{len(generated_videos)}")
        if sources:
            formatted += f"\n\n---\n📎 信息来源：{', '.join(sources)}"

        state["formatted_answer"] = formatted
        return state
