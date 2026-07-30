"""Shared state for multi-agent collaboration.

方案C3 · 新增多轮子循环必需字段：
- 三维充分性评分（text/image/script
- missing_keywords 三组关键词
- search_round_reports 每轮摘要供UI展示
- semantic_anchor 每张图的锚点
- video_storyboard 分镜脚本
"""

from __future__ import annotations

from typing import Any, TypedDict


class MultiAgentState(TypedDict, total=False):
    """Shared state passed between all agents in the multi-agent graph.

    Fields are grouped by responsibility:
    - User input: what the user asked and provided
    - Task management: orchestration state
    - Retrieval results: knowledge base + web search outputs
    - Vision analysis: OCR + image understanding
    - Content generation: text answer + images + charts
    - Audio: TTS output
    - Quality control: completeness assessment (三维独立评分 + 子循环控制)
    - Messages: conversation history for context
    """

    # ── User Input ──
    user_question: str
    user_images: list[str]  # file paths of uploaded images
    user_intent: str  # "text_qa" | "image_text_qa" | "chart_generation"
    requested_modalities: list[str]  # ["text", "image", "audio", "chart"]
    tts_preset_id: str  # "female_magnetic_anchor" | TTS_VOICE_PRESETS key

    # ── Task Management ──
    task_plan: list[dict[str, Any]]  # decomposed sub-tasks
    current_phase: str  # current execution phase
    agent_status: dict[str, str]  # each agent's status: "pending"|"running"|"done"|"skipped"|"failed"
    execution_log: list[dict[str, Any]]  # log of all agent executions

    # ── Retrieval Results ──
    kb_context: str  # knowledge base retrieved text
    kb_chunks: list[dict[str, Any]]  # raw retrieved chunks
    kb_score: float  # top relevance score from KB
    web_context: str  # web search text
    web_images: list[dict[str, Any]]  # images from web search, now includes local downloaded path + downloaded flag
    kb_images: list[dict[str, Any]]  # images from knowledge base with rank, caption, heading, score, doc_id
    # --- 方案C3·新增 · 缺失关键词（用于强化检索
    missing_keywords: dict[str, list[str]]  # {"text":[..], "image":[..."], "video_script":[...]}
    # --- 方案C3·新增 · 搜索轮次报告
    search_round_reports: list[dict[str, Any]]  # [{round, text_score, image_score, script_score, missing_summary}]
    # --- 方案C3·新增 · 搜索强化query，给检索专家下一轮使用
    next_round_extra_queries: list[str]

    # ── Vision Analysis ──
    ocr_results: dict[str, Any]  # {image_path: {words, full_text}}
    image_descriptions: dict[str, str]  # {image_path: description（含VL双引擎描述）
    relevant_images: list[dict[str, Any]]  # 每张带 semantic_anchor + rank
    # --- 方案D1·新增 · 每张图的语义锚点备份
    image_anchor_map: dict[str, dict[str, str]]

    # ── Content Generation ──
    text_answer: str  # core text answer
    generated_images: list[str]  # AI-generated image paths
    generated_charts: list[str]  # chart image paths
    generated_videos: list[str]  # AI-generated video paths
    formatted_answer: str  # final formatted answer with image markers
    answer_sections: list[dict[str, Any]]  # structured answer sections
    # --- 方案E4·新增 · 视频分镜脚本（给内容专家/UI前验用）
    video_storyboard: dict[str, Any]  # {"shots": [...], "status": "pending_user_confirm"|"auto"}
    # --- 方案H3·新增 · 是否由用户确认了脚本；UI点击按钮时修改为True后才生成视频
    video_storyboard_confirmed: bool
    # --- 方案E5·新增 · 用户可编辑覆盖脚本
    video_storyboard_user_override: dict[str, Any] | None

    # ── Audio ──
    audio_path: str  # TTS audio file path
    audio_duration: float  # audio duration in seconds
    subtitle_timestamps: list[dict[str, Any]]  # [{text, start, end}]

    # ── Quality Control · 方案C1·三维评分 ──
    completeness_score: float  # 兼容旧字段（text_score 别名）
    completeness_text_score: float  # 0-1 文字充分度
    completeness_image_score: float  # 0-1 图片充分度
    completeness_script_score: float  # 0-1 视频脚本素材充分度
    needs_more_search: bool  # whether to do another search round
    iteration_count: int  # current iteration (max MULTI_AGENT_MAX_ITERATIONS)
    quality_issues: list[str]  # identified quality issues
    missing_aspects: list[str]  # old field preserved

    # ── Metadata ──
    messages: list[dict[str, str]]  # conversation history
    session_id: str
    error: str  # global error message if any
    fallback_used: bool  # whether fallback was triggered
    trace: list[dict[str, str]]  # execution trace for UI display


def create_initial_state(
    question: str,
    images: list[str] | None = None,
    history: list[dict[str, str]] | None = None,
    session_id: str = "",
    tts_preset_id: str | None = None,
) -> MultiAgentState:
    """Create the initial state for a new multi-agent session."""
    from config.settings import TTS_DEFAULT_PRESET

    return MultiAgentState(
        user_question=question.strip(),
        user_images=images or [],
        user_intent="",
        requested_modalities=["text"],
        tts_preset_id=tts_preset_id or TTS_DEFAULT_PRESET,
        task_plan=[],
        current_phase="init",
        agent_status={},
        execution_log=[],
        kb_context="",
        kb_chunks=[],
        kb_score=0.0,
        web_context="",
        web_images=[],
        kb_images=[],
        missing_keywords={"text": [], "image": [], "video_script": []},
        search_round_reports=[],
        next_round_extra_queries=[],
        ocr_results={},
        image_descriptions={},
        relevant_images=[],
        image_anchor_map={},
        text_answer="",
        generated_images=[],
        generated_charts=[],
        generated_videos=[],
        formatted_answer="",
        answer_sections=[],
        video_storyboard={"shots": [], "status": "pending"},
        video_storyboard_confirmed=False,
        video_storyboard_user_override=None,
        audio_path="",
        audio_duration=0.0,
        subtitle_timestamps=[],
        completeness_score=0.0,
        completeness_text_score=0.0,
        completeness_image_score=0.0,
        completeness_script_score=0.0,
        needs_more_search=False,
        iteration_count=0,
        quality_issues=[],
        missing_aspects=[],
        messages=history or [],
        session_id=session_id,
        error="",
        fallback_used=False,
        trace=[],
    )
