"""Multi-Agent Manager — entry point and fallback handler.

Provides a unified interface for the multi-agent system with:
- Real-time streaming of agent execution steps via LangGraph graph.stream()
- Fallback to single-agent mode if multi-agent fails
- Rich event types for UI timeline rendering
- Error handling and graceful degradation
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from typing import Any

from config.settings import (
    ASSISTANT_MODE,
    MULTI_AGENT_AGENT_TIMEOUT,
    MULTI_AGENT_ENABLE_VIDEO_GEN,
)

from src.llm.deepseek_client import DeepSeekClient
from src.multiagent.state import MultiAgentState, create_initial_state

logger = logging.getLogger(__name__)

# ── Agent metadata for timeline display ──
AGENT_META: dict[str, dict[str, str]] = {
    "orchestrator": {
        "name": "调度官",
        "icon": "🎯",
        "desc": "意图分析与任务调度",
    },
    "retrieval": {
        "name": "检索专家",
        "icon": "🔍",
        "desc": "知识库检索与联网搜索",
    },
    "vision": {
        "name": "视觉专家",
        "icon": "👁️",
        "desc": "OCR识别与图片分析",
    },
    "content": {
        "name": "内容专家",
        "icon": "✍️",
        "desc": "图文内容生成",
    },
    "audio": {
        "name": "语音专家",
        "icon": "🔊",
        "desc": "TTS语音合成",
    },
}


class MultiAgentManager:
    """Manages multi-agent execution with fallback support.

    Usage:
        manager = MultiAgentManager()
        result = manager.ask("如何连接WiFi？", images=["photo.png"])
        # Or streaming:
        for event in manager.ask_stream("问题"):
            print(event)
    """

    def __init__(self, retriever=None):
        self._retriever = retriever
        self._graph = None

    @property
    def graph(self):
        """Lazily build the multi-agent graph."""
        if self._graph is None:
            from src.multiagent.graph import build_multiagent_graph
            self._graph = build_multiagent_graph()
        return self._graph

    # ── Non-streaming API ──

    def ask(
        self,
        question: str,
        images: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
        session_id: str = "",
    ) -> dict[str, Any]:
        """Run the multi-agent system and return the complete result."""
        if not DeepSeekClient.is_configured():
            return self._not_configured_result()

        start_time = time.time()
        try:
            result = self._run_graph(question, images, history, session_id)
            return self._format_result(result)
        except Exception as e:
            logger.error("Multi-agent execution failed: %s", e)
            fallback_result = self._fallback_to_single_agent(question, images, history)
            fallback_result["error"] = str(e)
            fallback_result["execution_time"] = time.time() - start_time
            return fallback_result

    # ── Streaming API (main entry for UI) ──

    def ask_stream(
        self,
        question: str,
        images: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
        session_id: str = "",
        enable_tts: bool = True,
        enable_image_gen: bool = True,
        enable_video_gen: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Stream multi-agent execution with real-time agent step events.

        Yields events:
        - {"event": "step_start", "agent": "retrieval", "name": "检索专家", "icon": "🔍", "desc": "..."}
        - {"event": "step_done", "agent": "retrieval", "name": "检索专家", "icon": "🔍", "duration": 1.2, "summary": "..."}
        - {"event": "status", "message": "..."}
        - {"event": "token", "text": "..."}
        - {"event": "image", "path": "...", "description": "..."}
        - {"event": "video", "path": "...", "description": "..."}
        - {"event": "chart", "path": "..."}
        - {"event": "audio", "path": "...", "duration": float}
        - {"event": "sources", "sources": [...]}
        - {"event": "done", "result": {...}}
        """
        if not DeepSeekClient.is_configured():
            yield {
                "event": "done",
                "result": self._not_configured_result(),
            }
            return

        start_time = time.time()
        steps_timeline: list[dict[str, Any]] = []

        # Emit orchestrator start
        yield self._step_start_event("orchestrator")
        yield {"event": "status", "message": "🎯 调度官分析意图中…"}

        try:
            # Build initial state with feature toggles
            initial_state = create_initial_state(
                question=question,
                images=images,
                history=history,
                session_id=session_id,
            )
            # Apply feature toggles to modalities
            modalities = set(initial_state.get("requested_modalities", ["text"]))
            if not enable_tts:
                modalities.discard("audio")
            if enable_image_gen:
                modalities.add("image")
            else:
                modalities.discard("image")
            if enable_video_gen and MULTI_AGENT_ENABLE_VIDEO_GEN:
                modalities.add("video")
            else:
                modalities.discard("video")
            initial_state["requested_modalities"] = list(modalities)

            # Use graph.stream() for real-time node-by-node execution
            final_state: dict[str, Any] = dict(initial_state)
            step_start_times: dict[str, float] = {}
            seen_nodes: set[str] = set()
            storyboard_pending_emit = False

            for chunk in self.graph.stream(
                initial_state,
                {"recursion_limit": 50},
            ):
                # chunk is a dict like {"node_name": updated_state}
                for node_name, node_state in chunk.items():
                    if node_name in seen_nodes:
                        continue
                    seen_nodes.add(node_name)

                    step_start = step_start_times.get(node_name, start_time)
                    step_duration = time.time() - step_start
                    final_state.update(node_state)

                    # Emit step_done with summary
                    summary = self._build_step_summary(node_name, node_state)
                    steps_timeline.append({
                        "agent": node_name,
                        "name": AGENT_META.get(node_name, {}).get("name", node_name),
                        "icon": AGENT_META.get(node_name, {}).get("icon", "⚙️"),
                        "duration": round(step_duration, 1),
                        "summary": summary,
                    })

                    yield self._step_done_event(node_name, step_duration, summary)

                    # A. Detect video_storyboard pending_user_confirm after content node
                    if node_name == "content" and node_state.get("video_storyboard") and node_state["video_storyboard"].get("status") == "pending_user_confirm":
                        yield {
                            "event": "storyboard",
                            "storyboard": node_state["video_storyboard"],
                            "text_answer_so_far": node_state.get("text_answer", ""),
                            "relevant_images": node_state.get("relevant_images", []),
                            "generated_images": node_state.get("generated_images", []),
                        }
                        storyboard_pending_emit = True

                    # Emit sources when retrieval completes
                    if node_name == "retrieval":
                        sources = self._format_sources(node_state)
                        if sources:
                            yield {"event": "sources", "sources": sources}
                        yield {"event": "status", "message": "🔍 检索完成，评估资料充分性…"}

                    # Predict next agent and emit step_start
                    next_agent = self._predict_next_agent(node_state)
                    if next_agent:
                        step_start_times[next_agent] = time.time()
                        yield self._step_start_event(next_agent)
                        yield {
                            "event": "status",
                            "message": f"{AGENT_META[next_agent]['icon']} {AGENT_META[next_agent]['name']}工作中…",
                        }

            elapsed = time.time() - start_time
            final_state["execution_time"] = elapsed
            final_state["_steps_timeline"] = steps_timeline

            # Stream the text answer
            text_answer = final_state.get("text_answer", "") or final_state.get("formatted_answer", "")
            if text_answer:
                yield {"event": "status", "message": "✍️ 生成回答中…"}
                chunk_size = 24
                for i in range(0, len(text_answer), chunk_size):
                    yield {"event": "token", "text": text_answer[i : i + chunk_size]}
                    time.sleep(0.015)

            # Emit generated images
            for img_path in final_state.get("generated_images", []):
                if img_path:
                    yield {"event": "image", "path": img_path, "description": "AI生成图片", "origin": "ai_generated", "source_label": "AI生成"}

            # Emit charts
            for chart_path in final_state.get("generated_charts", []):
                if chart_path:
                    yield {"event": "chart", "path": chart_path, "origin": "chart", "source_label": "图表"}

            # Emit generated videos
            for video_path in final_state.get("generated_videos", []):
                if video_path:
                    yield {"event": "video", "path": video_path, "description": "AI生成视频"}

            # Emit relevant images (from search/KB)
            for rel_img in final_state.get("relevant_images", []):
                if isinstance(rel_img, str) and rel_img:
                    yield {"event": "image", "path": rel_img, "description": "检索图片", "origin": "kb", "source_label": "知识库"}
                elif isinstance(rel_img, dict):
                    path = rel_img.get("path", rel_img.get("url", ""))
                    if path:
                        origin = rel_img.get("origin", "kb")
                        source_label = rel_img.get("source_label")
                        if source_label is None:
                            if origin == "kb":
                                source_label = "知识库"
                            elif origin == "web":
                                source_label = "网络"
                            elif origin == "user":
                                source_label = "用户上传"
                            else:
                                source_label = origin
                        yield {
                            "event": "image",
                            "path": path,
                            "description": rel_img.get("description", "检索图片"),
                            "origin": origin,
                            "source_label": source_label,
                        }

            # Emit audio
            audio_path = final_state.get("audio_path", "")
            if audio_path:
                yield {
                    "event": "audio",
                    "path": audio_path,
                    "duration": final_state.get("audio_duration", 0.0),
                }

            # Final done event
            result = self._format_result(final_state)
            result["_steps_timeline"] = steps_timeline
            result["execution_time"] = elapsed
            yield {"event": "done", "result": result}

        except Exception as e:
            logger.error("Multi-agent stream failed: %s", e, exc_info=True)
            yield {"event": "status", "message": "⚠️ 多Agent执行异常，降级到单Agent模式…"}

            fallback_result = self._fallback_to_single_agent(question, images, history)
            fallback_result["error"] = str(e)
            fallback_result["execution_time"] = time.time() - start_time
            fallback_result["_steps_timeline"] = steps_timeline

            answer = fallback_result.get("answer", "")
            chunk_size = 24
            for i in range(0, len(answer), chunk_size):
                yield {"event": "token", "text": answer[i : i + chunk_size]}

            yield {"event": "done", "result": fallback_result}

    # ── Helper methods ──

    def _step_start_event(self, agent: str) -> dict[str, Any]:
        meta = AGENT_META.get(agent, {"name": agent, "icon": "⚙️", "desc": ""})
        return {
            "event": "step_start",
            "agent": agent,
            "name": meta["name"],
            "icon": meta["icon"],
            "desc": meta["desc"],
        }

    def _step_done_event(self, agent: str, duration: float, summary: str) -> dict[str, Any]:
        meta = AGENT_META.get(agent, {"name": agent, "icon": "⚙️"})
        return {
            "event": "step_done",
            "agent": agent,
            "name": meta["name"],
            "icon": meta["icon"],
            "duration": round(duration, 1),
            "summary": summary,
        }

    def _build_step_summary(self, node_name: str, state: dict[str, Any]) -> str:
        """Build a short summary of what the agent accomplished."""
        if node_name == "orchestrator":
            intent = state.get("user_intent", "")
            modalities = state.get("requested_modalities", [])
            intent_labels = {
                "text_qa": "文本问答",
                "image_text_qa": "图文问答",
                "chart_generation": "图表生成",
            }
            parts = []
            if intent:
                parts.append(f"意图: {intent_labels.get(intent, intent)}")
            if modalities:
                parts.append(f"模态: {', '.join(modalities)}")
            return " · ".join(parts) if parts else "调度完成"

        elif node_name == "retrieval":
            kb_count = len(state.get("kb_chunks", []))
            web = bool(state.get("web_context"))
            img_count = len(state.get("relevant_images", []))
            parts = [f"知识库 {kb_count} 条"]
            if web:
                parts.append("联网补充")
            if img_count:
                parts.append(f"图片 {img_count} 张")
            return " · ".join(parts)

        elif node_name == "vision":
            ocr = bool(state.get("ocr_text"))
            img_desc = bool(state.get("image_descriptions"))
            parts = []
            if ocr:
                parts.append("OCR识别完成")
            if img_desc:
                parts.append("图片描述完成")
            return " · ".join(parts) if parts else "视觉分析完成"

        elif node_name == "content":
            answer_len = len(state.get("text_answer", ""))
            gen_imgs = len(state.get("generated_images", []))
            gen_videos = len(state.get("generated_videos", []))
            charts = len(state.get("generated_charts", []))
            parts = [f"回答 {answer_len} 字"]
            if gen_imgs:
                parts.append(f"生成图片 {gen_imgs}")
            if gen_videos:
                parts.append(f"生成视频 {gen_videos}")
            if charts:
                parts.append(f"图表 {charts}")
            return " · ".join(parts)

        elif node_name == "audio":
            dur = state.get("audio_duration", 0)
            return f"语音 {dur:.0f}s" if dur else "语音合成完成"

        return "完成"

    def _predict_next_agent(self, state: dict[str, Any]) -> str | None:
        """Predict which agent runs next based on current phase."""
        phase = state.get("current_phase", "")
        modalities = state.get("requested_modalities", ["text"])

        if phase == "intent_analyzed":
            return "retrieval"
        if phase == "retrieval_done":
            if state.get("needs_more_search", False):
                return "retrieval"
            if "image" in modalities and state.get("user_images"):
                return "vision"
            return "content"
        if phase == "vision_done":
            return "content"
        if phase == "content_done":
            if "audio" in modalities:
                return "audio"
            return None
        if phase == "audio_done":
            return None
        return None

    def _run_graph(
        self,
        question: str,
        images: list[str] | None,
        history: list[dict[str, str]] | None,
        session_id: str,
    ) -> dict[str, Any]:
        """Execute the multi-agent graph (non-streaming)."""
        from src.multiagent.graph import run_multiagent
        return run_multiagent(
            question=question,
            images=images,
            history=history,
            session_id=session_id,
        )

    def _not_configured_result(self) -> dict[str, Any]:
        return {
            "answer": "⚠️ DeepSeek API 未配置。请在 .env 中设置 DEEPSEEK_API_KEY 后重启服务。",
            "text_answer": "",
            "images": [],
            "charts": [],
            "videos": [],
            "audio_path": "",
            "trace": [],
            "intent": "",
            "modalities": [],
            "fallback_used": False,
            "error": "DeepSeek API not configured",
            "execution_time": 0.0,
        }

    def _format_result(self, state: dict[str, Any]) -> dict[str, Any]:
        """Format the multi-agent state into a clean result dict."""
        return {
            "answer": state.get("formatted_answer", "") or state.get("text_answer", ""),
            "text_answer": state.get("text_answer", ""),
            "images": state.get("generated_images", []),
            "charts": state.get("generated_charts", []),
            "videos": state.get("generated_videos", []),
            "relevant_images": state.get("relevant_images", []),
            "audio_path": state.get("audio_path", ""),
            "audio_duration": state.get("audio_duration", 0.0),
            "trace": state.get("trace", []),
            "intent": state.get("user_intent", ""),
            "modalities": state.get("requested_modalities", ["text"]),
            "sources": self._format_sources(state),
            "fallback_used": state.get("fallback_used", False),
            "error": state.get("error", ""),
            "execution_time": state.get("execution_time", 0.0),
            "kb_context": state.get("kb_context", ""),
            "completeness_score": state.get("completeness_score", 0.0),
            "iteration_count": state.get("iteration_count", 0),
            "video_storyboard": state.get("video_storyboard", None),
            "completeness_text_score": state.get("completeness_text_score", 0.0),
            "completeness_image_score": state.get("completeness_image_score", 0.0),
            "completeness_script_score": state.get("completeness_script_score", 0.0),
            "image_origins": self._collect_image_origins(state),
        }

    def _format_sources(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        """Format source information from state."""
        sources: list[dict[str, Any]] = []
        for chunk in state.get("kb_chunks", [])[:5]:
            sources.append({
                "type": "knowledge_base",
                "document_id": chunk.get("document_id", ""),
                "heading": chunk.get("heading_path", chunk.get("heading", "")),
                "content": (chunk.get("content") or "")[:280],
                "score": chunk.get("relevance_score", chunk.get("score", 0)),
            })

        if state.get("web_context"):
            sources.append({
                "type": "web_search",
                "content": state["web_context"][:280],
            })

        return sources

    def _fallback_to_single_agent(
        self,
        question: str,
        images: list[str] | None,
        history: list[dict[str, str]] | None,
    ) -> dict[str, Any]:
        """Fallback to the original single-agent HardwareAssistant."""
        logger.info("Falling back to single-agent mode")
        try:
            from src.assistant.hardware_assistant import HardwareAssistant

            assistant = HardwareAssistant(retriever=self._retriever)
            result = assistant.ask(
                question,
                use_memory=bool(history),
                paradigm="auto",
            )

            return {
                "answer": result.get("answer", ""),
                "text_answer": result.get("answer", ""),
                "images": [],
                "charts": [],
                "relevant_images": [],
                "audio_path": "",
                "trace": result.get("trace", []),
                "intent": "text_qa",
                "modalities": ["text"],
                "sources": result.get("sources", []),
                "fallback_used": True,
                "error": "",
            }
        except Exception as e:
            logger.error("Single-agent fallback also failed: %s", e)
            return {
                "answer": f"⚠️ 系统暂时不可用：{e}",
                "text_answer": "",
                "images": [],
                "charts": [],
                "relevant_images": [],
                "audio_path": "",
                "trace": [],
                "intent": "",
                "modalities": [],
                "sources": [],
                "fallback_used": True,
                "error": str(e),
            }

    def _collect_image_origins(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        """合并 relevant_images + generated_images + generated_charts，去重返回图片来源列表。

        每个元素含: {path, origin, source_label, title, relevance_score}
        """
        from pathlib import Path

        seen_paths: set[str] = set()
        result: list[dict[str, Any]] = []

        def _norm_path(p: str) -> str:
            try:
                return str(Path(p).resolve())
            except Exception:
                return p

        def _append(path: str, origin: str, source_label: str, title: str = "", relevance_score: float = 0.0):
            if not path:
                return
            key = _norm_path(path)
            if key in seen_paths:
                return
            seen_paths.add(key)
            result.append({
                "path": path,
                "origin": origin,
                "source_label": source_label,
                "title": title,
                "relevance_score": float(relevance_score or 0.0),
            })

        relevant_images = state.get("relevant_images", []) or []
        for rel_img in relevant_images:
            if isinstance(rel_img, str):
                _append(rel_img, origin="kb", source_label="知识库")
            elif isinstance(rel_img, dict):
                path = rel_img.get("path") or rel_img.get("local_path") or rel_img.get("url") or ""
                origin = rel_img.get("origin", "kb")
                source_label = rel_img.get("source_label")
                if source_label is None:
                    if origin == "kb":
                        source_label = "知识库"
                    elif origin == "web":
                        source_label = "网络"
                    elif origin == "user":
                        source_label = "用户上传"
                    else:
                        source_label = str(origin)
                title = rel_img.get("title") or rel_img.get("caption") or rel_img.get("heading") or ""
                score = rel_img.get("relevance_score") or rel_img.get("score") or 0.0
                _append(path, origin=origin, source_label=source_label, title=title, relevance_score=score)

        for p in state.get("generated_images", []) or []:
            _append(p, origin="ai_generated", source_label="AI生成", title="AI生成图片")

        for p in state.get("generated_charts", []) or []:
            _append(p, origin="chart", source_label="图表", title="数据图表")

        return result

    def confirm_and_generate_video(
        self,
        question: str,
        storyboard: dict[str, Any],
        *,
        relevant_images: list[dict[str, Any]] | None = None,
        generated_images: list[str] | None = None,
        user_override_shots: list[dict[str, Any]] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """用户确认分镜后，仅执行视频生成+可选音轨合成（不重跑全流程）。

        Yields:
            - {"event": "status", "message": "..."}
            - {"event": "video", "path": "...", "description": "..."}
            - {"event": "done", "result": {...}}
            - 若异常则降级返回 {"event": "error", "message": "..."} + done
        """
        from pathlib import Path

        relevant_images = list(relevant_images or [])
        generated_images = list(generated_images or [])

        yield {"event": "status", "message": "🎬 开始生成视频…"}

        try:
            sb = dict(storyboard or {})
            if user_override_shots:
                sb["shots"] = list(user_override_shots)

            from src.multiagent.agents.content_agent import ContentAgent

            content_agent = ContentAgent()
            yield {"event": "status", "message": "🎥 逐镜头合成视频中…"}

            final_video = content_agent._generate_video_from_storyboard(
                sb,
                question=question,
                relevant_images=relevant_images,
                generated_images=generated_images,
            )

            result: dict[str, Any] = {
                "video_storyboard": sb,
                "generated_videos": [],
            }

            if final_video and Path(final_video).exists():
                sb["status"] = "done"
                sb["final_video"] = final_video
                result["generated_videos"] = [final_video]
                yield {
                    "event": "video",
                    "path": final_video,
                    "description": "AI生成视频",
                }
                yield {"event": "status", "message": "🔊 处理音轨合成…"}

                has_tts = bool(sb.get("tts_preset_id") or sb.get("shots") and any(s.get("narration") for s in sb["shots"]))
                if has_tts:
                    try:
                        from src.multiagent.agents.audio_agent import AudioAgent

                        audio_agent = AudioAgent()
                        narration_text = "\n".join(
                            (s.get("narration") or "") for s in (sb.get("shots") or [])
                        ).strip()
                        if narration_text:
                            mini_state: dict[str, Any] = {
                                "formatted_answer": narration_text,
                                "text_answer": narration_text,
                                "generated_videos": [final_video],
                                "tts_preset_id": sb.get("tts_preset_id"),
                                "trace": [],
                            }
                            audio_result = audio_agent.execute(mini_state)
                            if audio_result.get("audio_path") and audio_result.get("generated_videos"):
                                mixed_video = audio_result["generated_videos"][0]
                                if Path(mixed_video).exists() and mixed_video != final_video:
                                    result["generated_videos"] = [mixed_video]
                                    result["audio_path"] = audio_result.get("audio_path", "")
                                    result["audio_duration"] = audio_result.get("audio_duration", 0.0)
                                    yield {
                                        "event": "video",
                                        "path": mixed_video,
                                        "description": "带音轨视频",
                                    }
                    except Exception as e_audio:
                        logger.warning("TTS 音轨合成失败（视频已生成）: %s", e_audio)

                yield {"event": "status", "message": "✅ 视频生成完成"}
                yield {"event": "done", "result": result}
            else:
                sb["status"] = "failed"
                sb["error"] = "视频生成未产生有效文件"
                result["video_storyboard"] = sb
                yield {"event": "error", "message": "视频生成失败：未产生有效视频文件"}
                yield {"event": "done", "result": result}

        except Exception as e:
            logger.error("confirm_and_generate_video 异常: %s", e, exc_info=True)
            err_result: dict[str, Any] = {
                "video_storyboard": storyboard,
                "generated_videos": [],
                "error": str(e),
            }
            yield {"event": "error", "message": f"视频生成异常：{e}"}
            yield {"event": "done", "result": err_result}


# ── Convenience function ──

_manager_instance: MultiAgentManager | None = None


def get_multiagent_manager(retriever=None) -> MultiAgentManager:
    """Get or create the singleton MultiAgentManager instance."""
    global _manager_instance
    if _manager_instance is None:
        _manager_instance = MultiAgentManager(retriever=retriever)
    return _manager_instance
