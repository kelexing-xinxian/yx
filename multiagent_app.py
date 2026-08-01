#!/usr/bin/env python3
"""Multi-Modal Multi-Agent Gradio Web UI.

Provides a rich multimodal interface with:
- Text + image input
- Text answer with image/chart embedding
- Audio playback (TTS)
- Agent execution trace visualization
- Multi-agent collaboration status
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (  # noqa: E402
    GRADIO_SERVER_PORT,
    GRADIO_SHARE,
    ensure_dirs,
)

ensure_dirs()

logger = logging.getLogger(__name__)

import gradio as gr  # noqa: E402

from src.llm.deepseek_client import DeepSeekClient  # noqa: E402
from src.rag.retriever import RAGRetriever  # noqa: E402
from src.multiagent.manager import MultiAgentManager  # noqa: E402

retriever = RAGRetriever()
_manager: MultiAgentManager | None = None

CUSTOM_CSS = """
.agent-header { text-align: center; padding: 20px 0; }
.agent-header h1 { font-size: 28px; margin: 0; color: #1e293b; }
.agent-header p { color: #64748b; margin: 8px 0 0; font-size: 14px; }
.capability-badge {
    display: inline-block; padding: 4px 12px; margin: 4px;
    border-radius: 16px; font-size: 12px; font-weight: 500;
}
.cap-text { background: #dbeafe; color: #1e40af; }
.cap-image { background: #fce7f3; color: #9f1239; }
.cap-audio { background: #d1fae5; color: #065f46; }
.cap-chart { background: #ede9fe; color: #5b21b6; }
"""


def _get_manager() -> MultiAgentManager:
    global _manager
    if _manager is None:
        _manager = MultiAgentManager(retriever=retriever)
    return _manager


MULTIMODAL_EXAMPLES = [
    "智能办公本如何连接WiFi？",
    "蓝牙耳机Air2怎么配对？配图说明",
    "对比智能办公本和普通平板的优缺点，生成图表",
    "详细讲解办公本的充电注意事项",
    "X5 Pro支持哪些功能？语音播报",
]


def chat_multiagent(
    message: str,
    history: list,
    images: list | None,
    enable_tts: bool,
    enable_image_gen: bool,
):
    """Handle multi-agent chat with multimodal input/output."""
    if not message.strip():
        yield history, "", "", "", _format_status_html("")
        return

    if not DeepSeekClient.is_configured():
        yield (
            history + [{"role": "user", "content": message}, {"role": "assistant", "content": "⚠️ DeepSeek API 未配置。请在 .env 中设置 DEEPSEEK_API_KEY。"}],
            "", "", "", _format_status_html("error", "DeepSeek API 未配置"),
        )
        return

    # Convert uploaded images to file paths
    image_paths: list[str] = []
    if images:
        from config.settings import IMAGE_OUTPUT_DIR
        IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        for i, img in enumerate(images):
            if img is not None:
                # Gradio may pass file path or PIL Image
                if isinstance(img, str):
                    image_paths.append(img)
                elif hasattr(img, "name"):
                    image_paths.append(img.name)
                else:
                    # Save PIL Image
                    import time as _time
                    path = str(IMAGE_OUTPUT_DIR / f"upload_{int(_time.time())}_{i}.png")
                    img.save(path)
                    image_paths.append(path)

    # Build conversation history for the manager
    conv_history = [
        {"role": h["role"], "content": h["content"]}
        for h in history[-6:]
        if isinstance(h, dict)
    ]

    user_turn = {"role": "user", "content": message.strip()}
    history_with_user = history + [user_turn]

    # Initial loading state
    yield (
        history_with_user,
        _format_status_html("loading", "调度官分析中…"),
        "",
        "",
        "",
    )

    # Run multi-agent with streaming
    partial_answer = ""
    status_text = ""
    sources_html = ""
    audio_path = ""
    image_gallery: list[str] = []
    final_result: dict[str, Any] | None = None

    for event in _get_manager().ask_stream(
        message.strip(),
        images=image_paths if image_paths else None,
        history=conv_history,
    ):
        kind = event.get("event")

        if kind == "status":
            status_text = event.get("message", "")
            yield (
                history_with_user,
                _format_status_html("loading", status_text),
                sources_html,
                image_gallery if image_gallery else None,
                audio_path or None,
            )

        elif kind == "token":
            partial_answer += event.get("text", "")
            streaming_history = history_with_user + [
                {"role": "assistant", "content": partial_answer}
            ]
            yield (
                streaming_history,
                _format_status_html("loading", status_text or "生成中…"),
                sources_html,
                image_gallery if image_gallery else None,
                audio_path or None,
            )

        elif kind == "image":
            img_path = event.get("path", "")
            if img_path:
                image_gallery.append(img_path)
                yield (
                    history_with_user + [{"role": "assistant", "content": partial_answer or "生成图片中…"}],
                    _format_status_html("loading", "图片生成完成"),
                    sources_html,
                    image_gallery,
                    audio_path or None,
                )

        elif kind == "chart":
            chart_path = event.get("path", "")
            if chart_path:
                image_gallery.append(chart_path)

        elif kind == "audio":
            audio_path = event.get("path", "")
            yield (
                history_with_user + [{"role": "assistant", "content": partial_answer}],
                _format_status_html("loading", "语音合成完成"),
                sources_html,
                image_gallery if image_gallery else None,
                audio_path,
            )

        elif kind == "done":
            final_result = event.get("result", {})

    # Final output
    result = final_result or {"answer": partial_answer}
    answer = result.get("answer", partial_answer)

    # Format final answer with multimodal markers
    if result.get("fallback_used"):
        answer += "\n\n⚠️ （多Agent模式异常，已降级到单Agent模式）"

    # Build sources HTML
    sources = result.get("sources", [])
    if sources:
        sources_html = _format_sources_html(sources)

    # Collect images
    gen_images = result.get("images", [])
    gen_charts = result.get("charts", [])
    all_media = gen_images + gen_charts

    audio_path = result.get("audio_path", "") or audio_path

    # Build status
    modalities = result.get("modalities", ["text"])
    intent = result.get("intent", "text_qa")
    exec_time = result.get("execution_time", 0.0)

    status_parts = [f"{exec_time:.1f}s"]
    status_parts.append(f"意图: {_intent_label(intent)}")
    status_parts.append(f"模态: {', '.join(modalities)}")
    if result.get("fallback_used"):
        status_parts.append("已降级")

    final_history = history_with_user + [{"role": "assistant", "content": answer}]

    yield (
        final_history,
        _format_status_html("done", " · ".join(status_parts)),
        sources_html,
        all_media if all_media else None,
        audio_path or None,
    )


def _intent_label(intent: str) -> str:
    labels = {
        "text_qa": "文本问答",
        "image_text_qa": "图文问答",
        "chart_generation": "图表生成",
    }
    return labels.get(intent, intent)


def _format_status_html(state: str, message: str = "") -> str:
    """Format agent status indicator."""
    colors = {
        "loading": "#f59e0b",
        "done": "#10b981",
        "error": "#ef4444",
    }
    icons = {
        "loading": "⏳",
        "done": "✅",
        "error": "❌",
    }
    color = colors.get(state, "#6b7280")
    icon = icons.get(state, "ℹ️")
    return f'<div style="padding:8px 16px;border-radius:8px;background:{color}15;color:{color};font-size:13px;">{icon} {message}</div>'


def _format_sources_html(sources: list[dict]) -> str:
    """Format source citations as HTML."""
    if not sources:
        return ""

    parts = ['<div style="margin-top:12px;padding:12px;background:#f8fafc;border-radius:8px;border:1px solid #e2e8f0;">']
    parts.append('<div style="font-size:12px;color:#64748b;margin-bottom:8px;">📎 信息来源</div>')

    for i, src in enumerate(sources[:5], 1):
        src_type = src.get("type", "unknown")
        type_labels = {
            "knowledge_base": "知识库",
            "web_search": "联网",
        }
        type_label = type_labels.get(src_type, src_type)
        content = src.get("content", src.get("heading", ""))[:200]
        score = src.get("score", 0)

        score_html = f' <span style="color:#94a3b8;">({score:.2f})</span>' if score else ""
        parts.append(
            f'<div style="margin-bottom:6px;padding:6px 8px;background:white;border-radius:4px;font-size:12px;">'
            f'<span style="color:#3b82f6;font-weight:600;">[{i}] {type_label}</span> '
            f'<span style="color:#475569;">{content}</span>'
            f'{score_html}'
            f'</div>'
        )

    parts.append("</div>")
    return "".join(parts)


def clear_multiagent_chat():
    """Clear the chat session."""
    return [], "", "", None, None, _format_status_html("")


def build_multiagent_ui() -> gr.Blocks:
    """Build the multimodal multi-agent Gradio UI."""
    css = CUSTOM_CSS
    with gr.Blocks(
        title="多模态多Agent协作知识问答",
    ) as demo:
        # Header
        gr.HTML("""
        <div class="agent-header">
            <h1>🤖 多模态多Agent协作知识问答系统</h1>
            <p>5个专业Agent协同工作：调度官 · 检索专家 · 视觉专家 · 内容专家 · 语音专家</p>
            <div>
                <span class="capability-badge cap-text">📄 文本问答</span>
                <span class="capability-badge cap-image">🖼️ 图文结合</span>
                <span class="capability-badge cap-chart">📊 图表生成</span>
                <span class="capability-badge cap-audio">🔊 语音播报</span>
            </div>
        </div>
        """)

        with gr.Row():
            # Left sidebar: settings
            with gr.Column(scale=1, min_width=250):
                gr.HTML("<h3>⚙️ 功能开关</h3>")
                enable_tts = gr.Checkbox(label="🔊 语音播报", value=True)
                enable_image_gen = gr.Checkbox(label="🖼️ 图片生成", value=True)

                gr.HTML("<hr style='margin:16px 0;'>")
                gr.HTML("<h3>📊 系统状态</h3>")
                status_display = gr.HTML(_format_status_html("done", "就绪"))

                gr.HTML("<hr style='margin:16px 0;'>")
                gr.HTML("<h3>💡 使用提示</h3>")
                gr.HTML("""
                <div style="font-size:12px;color:#64748b;line-height:1.6;">
                • 上传图片可获得图文结合问答<br>
                • 输入"语音播报"可获得语音朗读<br>
                • 输入"生成图表"可获得数据可视化<br>
                • 输入"配图"可生成AI示意图
                </div>
                """)

            # Center: chat area
            with gr.Column(scale=3, min_width=500):
                # Image upload
                with gr.Row():
                    image_input = gr.File(
                        label="📷 上传图片（可选）",
                        file_count="multiple",
                        file_types=["image"],
                        type="filepath",
                    )

                # Chatbot
                chatbot = gr.Chatbot(
                    label="对话",
                    height=450,
                    show_label=False,
                )

                # Input row
                with gr.Row():
                    msg_input = gr.Textbox(
                        label="提问",
                        placeholder="输入你的问题，可上传图片进行图文问答…",
                        lines=2,
                        scale=4,
                    )
                    send_btn = gr.Button("发送", variant="primary", scale=1)
                    clear_btn = gr.Button("清空", scale=1)

                # Examples
                gr.Examples(
                    examples=MULTIMODAL_EXAMPLES,
                    inputs=msg_input,
                )

            # Right sidebar: multimodal outputs
            with gr.Column(scale=2, min_width=300):
                gr.HTML("<h3>🖼️ 图片/图表</h3>")
                image_gallery = gr.Gallery(
                    label="生成的图片和图表",
                    show_label=False,
                    columns=2,
                    height=200,
                    object_fit="contain",
                )

                gr.HTML("<h3>🔊 语音播报</h3>")
                audio_output = gr.Audio(
                    label="TTS语音",
                    show_label=False,
                    type="filepath",
                )

                gr.HTML("<h3>📎 来源引用</h3>")
                sources_html = gr.HTML("")

        # Event handlers
        send_outputs = [
            chatbot,
            status_display,
            sources_html,
            image_gallery,
            audio_output,
        ]

        send_btn.click(
            chat_multiagent,
            inputs=[msg_input, chatbot, image_input, enable_tts, enable_image_gen],
            outputs=send_outputs,
        )

        msg_input.submit(
            chat_multiagent,
            inputs=[msg_input, chatbot, image_input, enable_tts, enable_image_gen],
            outputs=send_outputs,
        )

        clear_btn.click(
            clear_multiagent_chat,
            outputs=[chatbot, status_display, sources_html, image_gallery, audio_output, msg_input],
        )

    return demo


def main():
    """Launch the multi-agent web UI."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    demo = build_multiagent_ui()
    demo.launch(
        server_port=GRADIO_SERVER_PORT + 1,  # Use different port from original
        share=GRADIO_SHARE,
        show_error=True,
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
    )


if __name__ == "__main__":
    main()
