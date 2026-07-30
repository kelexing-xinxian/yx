"""Chat service - handles both single-agent and multi-agent chat logic.

Separates business logic from UI rendering for better testability.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from typing import Any

from config.settings import (
    AGENT_CHAT_STRATEGY,
    AGENT_CHAT_TOP_K,
    AGENT_DEFAULT_PARADIGM,
    AGENT_ENABLE_WEB,
    RAG_TOP_K,
)
from src.assistant.constants import PARADIGM_LABELS
from src.core.container import Application
from src.llm.deepseek_client import DeepSeekClient

logger = logging.getLogger(__name__)


class ChatService:
    """Handles chat interactions with single-agent and multi-agent modes.
    
    Methods:
        chat_single_agent: Stream chat via HardwareAssistant
        chat_multi_agent: Stream chat via MultiAgentManager
    """
    
    def __init__(self, app: Application | None = None) -> None:
        self._app = app or Application.get_instance()
    
    def chat_single_agent(
        self,
        message: str,
        history: list,
        category: str = "全部",
        strategy: str = "standard",
        top_k: int = 5,
        rerank: bool = False,
        selected_docs: list[str] | None = None,
        exclude_test: bool = True,
        paradigm: str = "auto",
        enable_web: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Stream chat responses from single-agent mode.
        
        Yields event dicts with keys:
            - event: 'status' | 'token' | 'done' | 'error'
            - data: payload specific to each event type
        """
        if not message.strip():
            yield {"event": "empty", "data": {"history": history}}
            return
        
        if not DeepSeekClient.is_configured():
            yield {
                "event": "error",
                "data": {
                    "message": "DeepSeek API 未配置。请在 .env 中设置 DEEPSEEK_API_KEY。"
                },
            }
            return
        
        assistant = self._app.assistant
        start = time.time()
        user_turn = {"role": "user", "content": message.strip()}
        history_with_user = history + [user_turn]
        
        yield {
            "event": "status",
            "data": {
                "history": history_with_user,
                "status": "检索中…",
            },
        }
        
        doc_ids = self._resolve_doc_ids(category, selected_docs, exclude_test)
        
        partial_answer = ""
        final_result = None
        
        for event in assistant.ask_stream(
            message.strip(),
            top_k=int(top_k),
            category=category,
            document_ids=doc_ids,
            strategy=strategy,
            rerank=rerank,
            paradigm=paradigm,
            enable_web=enable_web,
        ):
            kind = event.get("event")
            
            if kind == "retrieval":
                yield {
                    "event": "retrieval",
                    "data": {
                        "history": history_with_user,
                        "sources": event.get("sources") or [],
                        "paradigm_label": event.get("paradigm_label") or paradigm,
                        "trace": event.get("trace") or [],
                        "retrieval_ms": event.get("retrieval_ms") or 0,
                    },
                }
            elif kind == "status":
                yield {
                    "event": "status",
                    "data": {
                        "history": history_with_user,
                        "status": event.get("message") or "处理中…",
                    },
                }
            elif kind == "token":
                partial_answer += event.get("text") or ""
                streaming_history = history_with_user + [
                    {"role": "assistant", "content": partial_answer}
                ]
                yield {
                    "event": "token",
                    "data": {
                        "history": streaming_history,
                        "text": event.get("text") or "",
                        "partial_answer": partial_answer,
                    },
                }
            elif kind == "done":
                final_result = event.get("result") or {}
        
        elapsed = time.time() - start
        
        if final_result is None:
            final_result = {
                "answer": partial_answer or "未能生成回答，请重试。",
                "sources": [],
                "trace": [],
                "paradigm_label": paradigm,
                "paradigm": paradigm,
                "plan": [],
                "reflection": "",
            }
        
        sources = final_result.get("sources") or []
        citation = "".join(f" [{i}]" for i in range(1, len(sources) + 1))
        answer = (final_result.get("answer") or partial_answer) + (
            citation if sources else ""
        )
        
        final_history = history_with_user + [
            {"role": "assistant", "content": answer}
        ]
        
        status_parts = [f"{elapsed:.1f}s"]
        if category != "全部":
            status_parts.append(f"范围：{category}")
        status_parts.append(final_result.get("paradigm_label") or paradigm)
        if enable_web:
            status_parts.append("联网开")
        else:
            status_parts.append("联网关")
        if any(t.get("tool") == "web_search" for t in final_result.get("trace") or []):
            status_parts.append("已联网检索")
        if final_result.get("paradigm") == "fallback":
            status_parts.append("已降级")
        
        yield {
            "event": "done",
            "data": {
                "history": final_history,
                "answer": answer,
                "sources": sources,
                "trace": final_result.get("trace") or [],
                "plan": final_result.get("plan") or [],
                "reflection": final_result.get("reflection") or "",
                "paradigm_label": final_result.get("paradigm_label") or paradigm,
                "paradigm": final_result.get("paradigm") or paradigm,
                "status": " · ".join(status_parts),
                "elapsed": elapsed,
            },
        }
    
    def chat_multi_agent(
        self,
        message: str,
        history: list,
        images: list[str] | None = None,
        enable_tts: bool = True,
        enable_image_gen: bool = True,
        enable_video_gen: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Stream chat responses from multi-agent mode.
        
        Yields event dicts with multi-agent specific data including:
        - agent execution steps
        - timeline events
        - multimodal outputs
        """
        if not message.strip():
            yield {"event": "empty", "data": {"history": history}}
            return
        
        if not DeepSeekClient.is_configured():
            yield {
                "event": "error",
                "data": {
                    "message": "DeepSeek API 未配置。请在 .env 中设置 DEEPSEEK_API_KEY。"
                },
            }
            return
        
        manager = self._app.manager
        user_turn = {"role": "user", "content": message.strip()}
        history_with_user = history + [user_turn]
        
        yield {
            "event": "status",
            "data": {
                "history": history_with_user,
                "status": "调度官分析中…",
            },
        }
        
        partial_answer = ""
        final_result = None
        audio_path = ""
        image_gallery: list[str] = []
        video_gallery: list[str] = []

        for event in manager.ask_stream(
            message.strip(),
            images=images,
            history=history[-6:] if history else [],
            enable_tts=enable_tts,
            enable_image_gen=enable_image_gen,
            enable_video_gen=enable_video_gen,
        ):
            kind = event.get("event")
            
            if kind == "step_start":
                yield {
                    "event": "agent_step",
                    "data": {
                        "history": history_with_user,
                        "agent": event.get("agent"),
                        "action": "start",
                        "status": event.get("name", ""),
                        "message": event.get("desc", ""),
                    },
                }
            elif kind == "step_done":
                yield {
                    "event": "agent_step",
                    "data": {
                        "history": history_with_user,
                        "agent": event.get("agent"),
                        "action": "done",
                        "status": f"{event.get('duration', 0):.1f}s",
                        "message": event.get("summary", ""),
                    },
                }
            elif kind == "status":
                yield {
                    "event": "status",
                    "data": {
                        "history": history_with_user,
                        "status": event.get("message", ""),
                        "image_gallery": image_gallery,
                        "audio_path": audio_path or None,
                    },
                }
            elif kind == "token":
                partial_answer += event.get("text", "")
                streaming_history = history_with_user + [
                    {"role": "assistant", "content": partial_answer}
                ]
                yield {
                    "event": "token",
                    "data": {
                        "history": streaming_history,
                        "text": event.get("text", ""),
                        "partial_answer": partial_answer,
                        "image_gallery": image_gallery,
                        "audio_path": audio_path or None,
                    },
                }
            elif kind == "image":
                img_path = event.get("path", "")
                if img_path:
                    image_gallery.append(img_path)
                yield {
                    "event": "image",
                    "data": {
                        "history": history_with_user + [
                            {"role": "assistant", "content": partial_answer or "生成图片中…"}
                        ],
                        "image_gallery": image_gallery,
                        "audio_path": audio_path or None,
                    },
                }
            elif kind == "chart":
                chart_path = event.get("path", "")
                if chart_path:
                    image_gallery.append(chart_path)
                yield {
                    "event": "image",
                    "data": {
                        "history": history_with_user + [
                            {"role": "assistant", "content": partial_answer or "生成图表中…"}
                        ],
                        "image_gallery": image_gallery,
                        "audio_path": audio_path or None,
                    },
                }
            elif kind == "video":
                video_path = event.get("path", "")
                if video_path:
                    video_gallery.append(video_path)
                yield {
                    "event": "video",
                    "data": {
                        "history": history_with_user + [
                            {"role": "assistant", "content": partial_answer or "生成视频中…"}
                        ],
                        "video_gallery": video_gallery,
                        "image_gallery": image_gallery,
                        "audio_path": audio_path or None,
                    },
                }
            elif kind == "audio":
                audio_path = event.get("path", "")
                yield {
                    "event": "audio",
                    "data": {
                        "history": history_with_user + [
                            {"role": "assistant", "content": partial_answer}
                        ],
                        "status": "语音合成完成",
                        "image_gallery": image_gallery,
                        "audio_path": audio_path,
                    },
                }
            elif kind == "sources":
                yield {
                    "event": "sources",
                    "data": {
                        "history": history_with_user,
                        "sources": event.get("sources", []),
                    },
                }
            elif kind == "storyboard":
                yield {
                    "event": "storyboard",
                    "data": {
                        "history": history_with_user,
                        "storyboard": event.get("storyboard"),
                        "text_answer": event.get("text_answer_so_far", partial_answer),
                        "relevant_images": event.get("relevant_images", []),
                        "generated_images": event.get("generated_images", []),
                        "image_gallery": image_gallery,
                        "audio_path": audio_path or None,
                    },
                }
            elif kind == "done":
                final_result = event.get("result", {})
        
        result = final_result or {"answer": partial_answer}
        answer = result.get("answer", partial_answer)

        if result.get("fallback_used"):
            answer += "\n\n⚠️ （多Agent模式异常，已降级到单Agent模式）"

        sources = result.get("sources", [])
        gen_images = result.get("images", [])
        gen_charts = result.get("charts", [])
        gen_videos = result.get("videos", [])
        all_media = gen_images + gen_charts
        audio_path = result.get("audio_path", "") or audio_path

        status_parts = [f"{result.get('execution_time', 0):.1f}s"]
        status_parts.append(f"意图: {result.get('intent', 'text_qa')}")
        status_parts.append(f"模态: {', '.join(result.get('modalities', ['text']))}")
        if result.get("fallback_used"):
            status_parts.append("已降级")

        final_history = history_with_user + [
            {"role": "assistant", "content": answer}
        ]

        yield {
            "event": "done",
            "data": {
                "history": final_history,
                "answer": answer,
                "sources": sources,
                "image_gallery": all_media if all_media else image_gallery,
                "video_gallery": gen_videos if gen_videos else video_gallery,
                "audio_path": audio_path or None,
                "status": " · ".join(status_parts),
                "result": result,
                "storyboard": result.get("video_storyboard"),
                "completeness_text_score": result.get("completeness_text_score", 0.0),
                "completeness_image_score": result.get("completeness_image_score", 0.0),
                "completeness_script_score": result.get("completeness_script_score", 0.0),
                "image_origins": result.get("image_origins", []),
            },
        }
    
    def _resolve_doc_ids(
        self,
        category: str,
        selected_docs: list[str] | None,
        exclude_test: bool,
    ) -> list[str] | None:
        """Resolve document IDs based on category filter."""
        if category == "全部" and not selected_docs:
            return None
        
        catalog = self._app.catalog
        if selected_docs:
            return selected_docs
        
        if category != "全部":
            cat_ids = catalog.get_document_ids_by_category(category)
            if exclude_test:
                test_ids = catalog.get_document_ids_by_category("测试数据")
                if test_ids and cat_ids:
                    cat_ids = [d for d in cat_ids if d not in test_ids]
            return cat_ids if cat_ids else None
        
        return None

    def confirm_video_and_generate(
        self,
        question: str,
        storyboard: dict[str, Any],
        *,
        relevant_images: list[dict[str, Any]] | None = None,
        generated_images: list[str] | None = None,
        user_override_shots: list[dict[str, Any]] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """转发 confirm_and_generate_video 到 manager，包装成 UI 层一致的事件格式。"""
        manager = self._app.manager
        video_gallery: list[str] = []
        final_result: dict[str, Any] | None = None

        for event in manager.confirm_and_generate_video(
            question=question,
            storyboard=storyboard,
            relevant_images=relevant_images,
            generated_images=generated_images,
            user_override_shots=user_override_shots,
        ):
            kind = event.get("event")

            if kind == "status":
                yield {
                    "event": "status",
                    "data": {
                        "status": event.get("message", ""),
                        "video_gallery": video_gallery,
                    },
                }
            elif kind == "video":
                video_path = event.get("path", "")
                if video_path:
                    video_gallery.append(video_path)
                yield {
                    "event": "video",
                    "data": {
                        "video_gallery": video_gallery,
                        "description": event.get("description", ""),
                    },
                }
            elif kind == "error":
                yield {
                    "event": "error",
                    "data": {
                        "message": event.get("message", ""),
                        "video_gallery": video_gallery,
                    },
                }
            elif kind == "done":
                final_result = event.get("result", {})

        result = final_result or {}
        yield {
            "event": "done",
            "data": {
                "video_gallery": result.get("generated_videos", []) or video_gallery,
                "storyboard": result.get("video_storyboard", storyboard),
                "audio_path": result.get("audio_path"),
                "audio_duration": result.get("audio_duration", 0.0),
                "error": result.get("error", ""),
                "result": result,
            },
        }