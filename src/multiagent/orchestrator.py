"""Orchestrator Agent — the central coordinator for multi-agent collaboration.

方案C：调度官闭环
  C1 三维充分性评估（text/image/script 独立阈值）
  C2 缺失关键词生成（missing_keywords 三类 + next_round_extra_queries 给检索专家
  C3 多轮搜索子循环（最多 3 轮 + search_round_reports UI摘要）
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from config.settings import (
    COMPLETENESS_IMAGE_THRESHOLD,
    COMPLETENESS_SCRIPT_THRESHOLD,
    COMPLETENESS_TEXT_THRESHOLD,
    MULTI_AGENT_MAX_ITERATIONS,
)

from src.llm.deepseek_client import DeepSeekClient
from src.multiagent.state import MultiAgentState

logger = logging.getLogger(__name__)

ORCHESTRATOR_SYSTEM_PROMPT = """你是多模态知识问答系统的调度官（Orchestrator），负责协调4个专业Agent完成用户的多模态知识问答。

你的团队：
- 检索专家（retrieval）：负责知识库检索、百度网络搜索、图片搜索
- 视觉专家（vision）：负责OCR图片识别、图片理解、图文相关性判断
- 内容专家（content）：负责文本回答生成、图表生成、图片生成、视频生成、图文结合
- 语音专家（audio）：负责TTS语音合成、语音播报

你的职责：
1. 分析用户问题，识别需要的输出模态（文本/图片/视频/图表/语音）
2. 制定执行计划，决定调用哪些Agent、以什么顺序
3. 监控执行过程，判断资料是否充分
4. 整合所有Agent的产出，确保回答连贯、专业、规范

调度规则：
- 纯文本知识问答 → 先检索专家，再内容专家
- 图文结合问答 → 检索专家 + 视觉专家（并行）→ 内容专家
- 需要图片/视频生成 → 内容专家根据检索结果生成相应媒体
- 需要语音播报 → 内容专家完成后 → 语音专家
- 资料不足时 → 检索专家补充搜索 → 重新评估（最多3轮）"""

INTENT_PROMPT = """分析以下用户请求，判断需要的输出模态和意图类型。

用户问题：{question}
用户是否上传图片：{has_images}

请输出严格JSON格式（不要代码块）：
{{
  "intent": "text_qa | image_text_qa | chart_generation",
  "modalities": ["text", "image", "video", "audio", "chart"],
  "needs_web_search": true/false,
  "needs_image_generation": true/false,
  "needs_video_generation": true/false,
  "needs_chart": true/false,
  "needs_tts": true/false,
  "reasoning": "简要说明判断依据"
}}

判断依据：
- 如果用户要求"语音播报"/"读出来"/"播放" → needs_tts=true
- 如果用户要求"图表"/"对比图"/"数据可视化" → needs_chart=true
- 如果用户上传了图片 → intent=image_text_qa, modalities包含image
- 如果用户要求"图文结合"/"配图"/"生成图片" → needs_image_generation=true, modalities包含image
- 如果用户要求"生成视频"/"视频演示"/"动态演示" → needs_video_generation=true, modalities包含video
- 如果问题涉及操作步骤、使用教程、动态效果，适合用视频演示 → needs_video_generation=true, modalities包含video
- 默认纯文本问答：modalities=["text"]"""


COMPLETENESS_3D_PROMPT = """你是多模态问答的资料充分性评估专家。请从【文字充分度】、【图片充分度】、【视频脚本素材充分度】三个维度对现有资料独立评分，并输出缺失关键词。

用户问题：{question}
请求输出模态：{modalities}

【已有文字资料】（知识库+网络搜索拼接摘要）：
{kb_context}
{web_context}

【已有图片资料】（已按相关性排序的前5张）：
{images_list}

请输出严格JSON格式（不要代码块，不要多余文字）：
{{
  "text_score": 0.0到1.0,
  "image_score": 0.0到1.0,
  "script_score": 0.0到1.0,
  "needs_more_search": true/false,
  "missing_keywords": {{
    "text": ["文字回答缺的关键词/主题/型号/步骤"],
    "image": ["图片资料缺的画面/部件/场景关键词"],
    "video_script": ["视频分镜缺的素材关键词/关键帧/操作画面"]
  }},
  "next_round_queries": ["下一轮搜索需要的3-5条强化检索关键词（短语形式，如"讯飞Air3充电接口", "讯飞Air3按键示意"）"],
  "missing_summary": "100字以内摘要，供UI时间线展示"
}}

评分标准：
- text_score：0.7以上认为文字充分（COMPLETENESS_TEXT_THRESHOLD={text_thr:.2f}）
- image_score：0.5以上认为图片充分（COMPLETENESS_IMAGE_THRESHOLD={img_thr:.2f}）
- script_score：0.6以上认为视频脚本素材充分（仅当请求video时才关注，否则可置1.0）(COMPLETENESS_SCRIPT_THRESHOLD={scr_thr:.2f})
- 只有三个维度中有任一维度 < 阈值 且 搜索轮次未达上限时 needs_more_search=true
"""


def analyze_intent(state: MultiAgentState) -> MultiAgentState:
    """Analyze user input to determine intent and required modalities."""
    question = state.get("user_question", "")
    has_images = bool(state.get("user_images"))

    existing_modalities = set(state.get("requested_modalities", []) or ["text"])

    intent, modalities = _heuristic_intent(question, has_images)

    modalities = list(set(modalities) | existing_modalities)
    if "text" not in modalities:
        modalities.append("text")

    if intent:
        state["user_intent"] = intent
        state["requested_modalities"] = modalities
        state["current_phase"] = "intent_analyzed"
        state["trace"].append({
            "tool": "orchestrator_intent",
            "input": question[:200],
            "output": f"intent={intent}, modalities={modalities}",
        })
        return state

    try:
        client = DeepSeekClient()
        prompt = INTENT_PROMPT.format(
            question=question,
            has_images="是" if has_images else "否",
        )
        response = client.chat(
            [{"role": "system", "content": ORCHESTRATOR_SYSTEM_PROMPT},
             {"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.1,
        )
        cleaned = re.sub(r"^```(?:json)?\s*", "", response.strip())
        cleaned = re.sub(r"\s*```$", "", cleaned)
        intent_data = json.loads(cleaned)

        state["user_intent"] = intent_data.get("intent", "text_qa")
        llm_modalities = set(intent_data.get("modalities", ["text"]))
        merged_modalities = list(llm_modalities | existing_modalities)
        if "text" not in merged_modalities:
            merged_modalities.append("text")
        state["requested_modalities"] = merged_modalities
        intent_data["modalities"] = merged_modalities
        state["task_plan"] = _build_task_plan(intent_data)
    except Exception as e:
        logger.warning("Intent analysis via LLM failed, using heuristic: %s", e)
        state["user_intent"] = "text_qa"
        modalities = list(set(["text"]) | existing_modalities)
        if "text" not in modalities:
            modalities.append("text")
        state["requested_modalities"] = modalities

    state["current_phase"] = "intent_analyzed"
    state["trace"].append({
        "tool": "orchestrator_intent",
        "input": question[:200],
        "output": f"intent={state['user_intent']}, modalities={state['requested_modalities']}",
    })
    return state


def _heuristic_intent(question: str, has_images: bool) -> tuple[str, list[str]]:
    """Quick heuristic-based intent detection."""
    q = question.lower()

    needs_tts = any(kw in q for kw in ["语音", "播报", "读出来", "播放", "朗读", "tts", "语音播报"])
    needs_chart = any(kw in q for kw in ["图表", "对比图", "柱状图", "饼图", "折线图", "数据可视化", "chart"])
    needs_image_gen = any(kw in q for kw in ["配图", "生成图片", "画图", "示意图", "图示"])
    needs_video_gen = any(kw in q for kw in ["生成视频", "视频演示", "动态演示", "视频", "操作视频"])

    modalities = ["text"]
    if needs_chart:
        modalities.append("chart")
    if needs_image_gen or has_images:
        modalities.append("image")
    if needs_video_gen:
        modalities.append("video")
    if needs_tts:
        modalities.append("audio")

    if has_images:
        intent = "image_text_qa"
    elif needs_chart:
        intent = "chart_generation"
    else:
        intent = "text_qa"

    return intent, modalities


def _build_task_plan(intent_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Build execution plan from intent analysis."""
    plan: list[dict[str, Any]] = []
    modalities = intent_data.get("modalities", ["text"])

    plan.append({
        "step": 1,
        "agent": "retrieval",
        "action": "search_knowledge_base",
        "parallel_with": "vision" if "image" in modalities else None,
    })

    if "image" in modalities:
        plan.append({
            "step": 2,
            "agent": "vision",
            "action": "analyze_images",
            "parallel_with": "retrieval",
        })

    plan.append({
        "step": 3,
        "agent": "content",
        "action": "generate_answer",
        "depends_on": ["retrieval", "vision"] if "image" in modalities else ["retrieval"],
    })

    if "audio" in modalities:
        plan.append({
            "step": 4,
            "agent": "audio",
            "action": "synthesize_speech",
            "depends_on": ["content"],
        })

    return plan


def _fmt_images_list(state: MultiAgentState) -> str:
    """组装images_list摘要（供三维评估LLM参考）。"""
    items: list[dict[str, Any]] = []
    # 优先 relevant_images（视觉专家已过滤打标），其次 kb_images，再次 web_images
    for src_name, src in (
        ("relevant_images", state.get("relevant_images", []) or []),
        ("kb_images", state.get("kb_images", []) or []),
        ("web_images", state.get("web_images", []) or []),
    ):
        for rec in src:
            if len(items) >= 5:
                break
            title = rec.get("title") or rec.get("caption") or ""
            heading = rec.get("heading") or rec.get("heading_path") or ""
            score = float(rec.get("score", 0.0) or 0.0)
            items.append({"src": src_name, "title": title, "heading": heading, "score": f"{score:.2f}"})
        if len(items) >= 5:
            break
    if not items:
        return "（无）"
    return "\n".join(
        f"  - 排名{i+1} 来源:{x['src']} 标题:{x['title'][:40]} 章节:{x['heading'][:30]} 相关性:{x['score']}"
        for i, x in enumerate(items)
    )


def assess_completeness(state: MultiAgentState) -> MultiAgentState:
    """方案C1·三维充分性评估 + C2·缺失关键词 + C3·搜索轮次报告。"""
    kb_context = state.get("kb_context", "") or ""
    web_context = state.get("web_context", "") or ""
    modalities = state.get("requested_modalities", ["text"]) or ["text"]
    kb_score = state.get("kb_score", 0.0)
    question = state.get("user_question", "")

    search_round_idx = len(state.get("search_round_reports", []) or []) + 1

    try:
        client = DeepSeekClient()
        # 方案G：使用 chat_json 强结构化输出
        prompt = COMPLETENESS_3D_PROMPT.format(
            question=question,
            modalities=modalities,
            kb_context=("【知识库文本摘要】\n" + kb_context[:1200]) if kb_context.strip() else "【知识库文本摘要】（无）",
            web_context=("【网络搜索文本摘要】\n" + web_context[:1200]) if web_context.strip() else "【网络搜索文本摘要】（无）",
            images_list=_fmt_images_list(state),
            text_thr=COMPLETENESS_TEXT_THRESHOLD,
            img_thr=COMPLETENESS_IMAGE_THRESHOLD,
            scr_thr=COMPLETENESS_SCRIPT_THRESHOLD,
        )
        schema = {
            "text_score": "float(0-1)",
            "image_score": "float(0-1)",
            "script_score": "float(0-1)",
            "needs_more_search": "bool",
            "missing_keywords": {"text": "[str]", "image": "[str]", "video_script": "[str]"},
            "next_round_queries": "[str]",
            "missing_summary": "str",
        }
        assessment = client.chat_json(
            [{"role": "user", "content": prompt}],
            max_tokens=1024,
            temperature=0.1,
            schema=schema,
        )
    except Exception as e:
        logger.warning("三维充分性评估 LLM 失败，使用启发式兜底：%s", e)
        # 启发式兜底
        text_len = len(kb_context.strip()) + len(web_context.strip())
        text_score = min(max((text_len - 100) / 800.0, 0.0), 1.0) if text_len > 0 else 0.0
        image_count = (
            len(state.get("relevant_images", []) or [])
            + len(state.get("kb_images", []) or [])
            + len(state.get("web_images", []) or [])
        )
        image_score = min(image_count / 3.0, 1.0)
        script_score = 1.0 if "video" not in modalities else min(image_count / 5.0 + text_score * 0.3, 1.0)
        assessment = {
            "text_score": round(text_score, 2),
            "image_score": round(image_score, 2),
            "script_score": round(script_score, 2),
            "needs_more_search": text_score < COMPLETENESS_TEXT_THRESHOLD or image_score < COMPLETENESS_IMAGE_THRESHOLD,
            "missing_keywords": {"text": [], "image": [], "video_script": []},
            "next_round_queries": [],
            "missing_summary": f"启发式评估：文字长度{text_len}，图片数量{image_count}",
        }

    # 写入三维评分
    text_score = float(assessment.get("text_score", 0.0) or 0.0)
    image_score = float(assessment.get("image_score", 0.0) or 0.0)
    script_score = float(assessment.get("script_score", 0.0) or 0.0)
    state["completeness_text_score"] = text_score
    state["completeness_image_score"] = image_score
    state["completeness_script_score"] = script_score
    # 兼容旧字段：取最低的三维评分
    state["completeness_score"] = min(text_score, image_score, script_score) if modalities != ["text"] else text_score

    # 缺失关键词 & 下一轮强化检索query
    state["missing_keywords"] = {
        "text": list(assessment.get("missing_keywords", {}).get("text", []) or []),
        "image": list(assessment.get("missing_keywords", {}).get("image", []) or []),
        "video_script": list(assessment.get("missing_keywords", {}).get("video_script", []) or []),
    }
    state["next_round_extra_queries"] = list(assessment.get("next_round_queries", []) or [])
    missing_summary = str(assessment.get("missing_summary", "") or "")

    # needs_more_search 最终决策（按三维独立阈值 + 迭代上限判断）
    text_incomplete = text_score < COMPLETENESS_TEXT_THRESHOLD
    img_incomplete = image_score < COMPLETENESS_IMAGE_THRESHOLD
    scr_incomplete = ("video" in modalities) and (script_score < COMPLETENESS_SCRIPT_THRESHOLD)
    below_any_threshold = text_incomplete or img_incomplete or scr_incomplete

    iteration = int(state.get("iteration_count", 0) or 0)
    under_limit = iteration < MULTI_AGENT_MAX_ITERATIONS
    force = bool(assessment.get("needs_more_search", False))
    state["needs_more_search"] = under_limit and (below_any_threshold or force)

    # C3: 搜索轮次报告（UI时间线展示）
    round_report = {
        "round": search_round_idx,
        "iteration": iteration,
        "text_score": round(text_score, 3),
        "image_score": round(image_score, 3),
        "script_score": round(script_score, 3),
        "text_threshold": COMPLETENESS_TEXT_THRESHOLD,
        "image_threshold": COMPLETENESS_IMAGE_THRESHOLD,
        "script_threshold": COMPLETENESS_SCRIPT_THRESHOLD,
        "needs_more": state["needs_more_search"],
        "missing_summary": missing_summary,
        "missing_keywords": dict(state["missing_keywords"]),
    }
    reports = list(state.get("search_round_reports", []) or [])
    reports.append(round_report)
    state["search_round_reports"] = reports

    # quality_issues（兼容旧字段）
    issues: list[str] = []
    if text_incomplete:
        issues.append(f"文字充分度不足({text_score:.2f}<{COMPLETENESS_TEXT_THRESHOLD:.2f})")
    if img_incomplete:
        issues.append(f"图片充分度不足({image_score:.2f}<{COMPLETENESS_IMAGE_THRESHOLD:.2f})")
    if scr_incomplete:
        issues.append(f"视频脚本素材不足({script_score:.2f}<{COMPLETENESS_SCRIPT_THRESHOLD:.2f})")
    state["quality_issues"] = issues

    if not under_limit and below_any_threshold:
        issues.append("搜索轮次已达上限，继续用现有资料生成")
        state["quality_issues"] = issues

    state["current_phase"] = "completeness_assessed"
    state["trace"].append({
        "tool": "orchestrator_assess_3d",
        "input": f"kb_score={kb_score:.2f}, itr={iteration}",
        "output": (
            f"T={text_score:.2f}/I={image_score:.2f}/S={script_score:.2f}, "
            f"needs_more={state['needs_more_search']}, missing_txt={len(state['missing_keywords']['text'])}"
        ),
    })
    return state


def route_from_orchestrator(state: MultiAgentState) -> str:
    """Determine which agent to call next based on current state."""
    phase = state.get("current_phase", "init")
    iteration = state.get("iteration_count", 0)

    if phase in ("init", "intent_analyzed"):
        return "retrieval"

    if phase == "retrieval_done":
        return "orchestrator"  # 每次检索完必须走 三维评估

    if phase == "completeness_assessed":
        if state.get("needs_more_search", False) and iteration < MULTI_AGENT_MAX_ITERATIONS:
            # 进入下一轮搜索子循环（迭代计数器在 retrieval agent 入口处 increment）
            return "retrieval"
        modalities = state.get("requested_modalities", ["text"]) or ["text"]
        if "image" in modalities and state.get("user_images"):
            return "vision"
        return "content"

    if phase == "vision_done":
        return "content"

    if phase == "content_done":
        modalities = state.get("requested_modalities", ["text"]) or ["text"]
        if "audio" in modalities:
            return "audio"
        return "end"

    if phase == "audio_done":
        return "end"

    return "end"


def merge_results(state: MultiAgentState) -> MultiAgentState:
    """Merge all agent outputs into a final integrated result."""
    text_answer = state.get("text_answer", "")
    formatted_answer = state.get("formatted_answer", "")
    generated_images = state.get("generated_images", []) or []
    generated_charts = state.get("generated_charts", []) or []
    generated_videos = state.get("generated_videos", []) or []
    audio_path = state.get("audio_path", "")

    final_answer = formatted_answer or text_answer

    if not formatted_answer and generated_images:
        image_markers = "\n\n".join(
            f"[图片 {i+1}]" for i in range(len(generated_images))
        )
        final_answer = f"{text_answer}\n\n{image_markers}"

    if not formatted_answer and generated_videos:
        video_markers = "\n\n".join(
            f"[演示视频 {i+1}]" for i in range(len(generated_videos))
        )
        final_answer = f"{final_answer}\n\n{video_markers}"

    state["formatted_answer"] = final_answer
    state["current_phase"] = "completed"

    state["trace"].append({
        "tool": "orchestrator_merge",
        "input": "merge_all",
        "output": (
            f"answer={len(final_answer)}chars, "
            f"images={len(generated_images)}, charts={len(generated_charts)}, "
            f"videos={len(generated_videos)}, audio={bool(audio_path)}"
        ),
    })

    return state
