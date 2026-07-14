#!/usr/bin/env python3
"""Gradio Web UI for T2 Hardware Assistant - polished frontend."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import GRADIO_SERVER_PORT, ensure_dirs  # noqa: E402

ensure_dirs()

import gradio as gr  # noqa: E402

from src.assistant.hardware_assistant import HardwareAssistant  # noqa: E402
from src.rag.retriever import RAGRetriever  # noqa: E402

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
assistant: HardwareAssistant | None = None
retriever = RAGRetriever()
last_sources: list[dict] = []

CSS_PATH = PROJECT_ROOT / "frontend" / "theme.css"
CUSTOM_CSS = CSS_PATH.read_text(encoding="utf-8") if CSS_PATH.exists() else ""

EXAMPLE_QUESTIONS = [
    "如何给设备充电？",
    "电源按键有哪些功能？",
    "电磁笔怎么使用？",
    "如何创建一篇新写作？",
    "笔记如何加密？",
    "如何连接 WiFi？",
    "邮件怎么登录 QQ 邮箱？",
    "如何恢复出厂设置？",
]


def _format_sources_html(sources: list[dict]) -> str:
    if not sources:
        return '<p style="color:#64748b;">暂无参考来源，发送问题后将显示检索结果。</p>'
    parts = []
    for i, s in enumerate(sources, 1):
        score = s.get("score", 0)
        heading = s.get("heading", "未知章节")
        content = s.get("content", "")[:120]
        parts.append(
            f'<div class="source-item">'
            f'<div class="source-score">参考 {i} · 相似度 {score:.3f}</div>'
            f'<div class="source-heading">{heading}</div>'
            f'<div class="source-content">{content}...</div>'
            f'</div>'
        )
    return "".join(parts)


def init_assistant() -> tuple[str, str, str]:
    """Initialize assistant and update status panels."""
    global assistant
    try:
        assistant = HardwareAssistant()
        stats = assistant.get_stats()
        status = (
            '<span class="status-ready">● 已就绪</span><br>'
            f"知识库 {stats['知识库条目']} 条 · {stats['当前文档']}"
        )
        init_msg = (
            f"✅ 初始化成功\n"
            f"知识库：{stats['知识库条目']} 条\n"
            f"文档：{stats['当前文档']}\n"
            f"会话：{stats['会话ID']}"
        )
        stats_html = _build_stats_html(stats)
        return status, init_msg, stats_html
    except Exception as e:
        status = '<span class="status-wait">● 未就绪</span><br>请配置 SPARK_API_KEY'
        return status, f"❌ 初始化失败：{e}", ""


def _build_stats_html(stats: dict) -> str:
    items = [
        ("提问次数", stats.get("questions_asked", stats.get("提问次数", 0))),
        ("知识库", stats.get("知识库条目", 0)),
        ("对话消息", stats.get("total_messages", 0)),
        ("当前文档", stats.get("当前文档", "-")),
    ]
    cards = "".join(
        f'<div class="stat-item"><div class="stat-num">{v}</div>'
        f'<div class="stat-label">{k}</div></div>'
        for k, v in items[:3]
    )
    doc = items[3][1]
    return (
        f'<div class="stat-grid">{cards}</div>'
        f'<p style="margin-top:12px;color:#64748b;font-size:0.85rem;">'
        f'📄 文档：{doc}</p>'
    )


def chat_respond(message: str, history: list) -> tuple[list, str, str]:
    """Handle chat: RAG + Spark, update sources panel."""
    global last_sources

    if not message.strip():
        return history, _format_sources_html(last_sources), ""

    if assistant is None:
        reply = "⚠️ 请先在左侧点击 **「启动助手」** 完成初始化。"
        history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": reply}]
        return history, _format_sources_html([]), ""

    result = assistant.ask(message)
    answer = result["answer"]
    last_sources = result.get("sources", [])

    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]
    stats_html = _build_stats_html(assistant.get_stats()) if assistant else ""
    return history, _format_sources_html(last_sources), stats_html


def search_only(query: str, top_k: int) -> tuple[str, str]:
    """Knowledge retrieval without LLM (demo / debug)."""
    global last_sources
    if not query.strip():
        return "请输入检索关键词。", _format_sources_html([])

    chunks = retriever.retrieve(query, top_k=int(top_k))
    last_sources = [
        {
            "heading": c.get("heading_path", ""),
            "content": c.get("content", ""),
            "score": c.get("score", 0),
        }
        for c in chunks
    ]

    lines = [f"共检索到 {len(chunks)} 条相关内容：\n"]
    for i, c in enumerate(chunks, 1):
        lines.append(f"**{i}. [{c.get('score', 0):.3f}] {c.get('heading_path', '')}**")
        content = c.get("content", "")
        lines.append(content[:200] + ("..." if len(content) > 200 else ""))
        lines.append("")

    return "\n".join(lines), _format_sources_html(last_sources)


def clear_chat() -> tuple[list, str]:
    global last_sources
    last_sources = []
    if assistant:
        assistant.memory.clear()
    return [], _format_sources_html([])


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="讯飞星火 T2 硬件助手") as demo:
        # ---- Header ----
        gr.HTML(
            """
            <div class="app-header">
                <h1>🔧 讯飞星火 T2 智能办公本 · 硬件助手</h1>
                <p>基于 RAG 知识库检索 + 讯飞星火大模型，为您解答设备使用问题</p>
                <span class="app-badge">📘 T2使用说明书</span>
                <span class="app-badge">🧠 BGE + Milvus</span>
                <span class="app-badge">✨ 讯飞星火</span>
            </div>
            """
        )

        with gr.Row(equal_height=False):
            # ---- Left Sidebar ----
            with gr.Column(scale=1, min_width=260):
                gr.Markdown("### ⚙️ 系统状态")
                status_html = gr.HTML(
                    '<span class="status-wait">● 未就绪</span><br>请点击下方按钮初始化'
                )
                init_btn = gr.Button("🚀 启动助手", variant="primary", size="lg")
                init_log = gr.Textbox(
                    label="初始化日志",
                    lines=4,
                    interactive=False,
                    show_label=True,
                )

                gr.Markdown("### 📊 会话统计")
                stats_panel = gr.HTML(
                    '<p style="color:#64748b;">初始化后显示统计信息</p>'
                )

                gr.Markdown("### 💡 快捷提问")
                quick_btns = []
                for q in EXAMPLE_QUESTIONS[:4]:
                    quick_btns.append(gr.Button(q, size="sm", elem_classes=["example-chip"]))

            # ---- Main Chat ----
            with gr.Column(scale=2, min_width=400):
                with gr.Tabs():
                    with gr.Tab("💬 智能问答", id="chat_tab"):
                        chatbot = gr.Chatbot(
                            label="对话",
                            height=480,
                            show_label=False,
                        )

                        with gr.Row():
                            msg_input = gr.Textbox(
                                label="输入您的问题",
                                placeholder="例如：如何给设备充电？电磁笔怎么使用？",
                                lines=2,
                                scale=4,
                                show_label=False,
                            )
                            send_btn = gr.Button("发送 ➤", variant="primary", scale=1, min_width=80)

                        with gr.Row():
                            clear_btn = gr.Button("🗑️ 清空对话", size="sm")
                            gr.Examples(
                                examples=[[q] for q in EXAMPLE_QUESTIONS],
                                inputs=msg_input,
                                label="常见问题",
                            )

                    with gr.Tab("🔍 知识检索", id="search_tab"):
                        gr.Markdown("直接检索知识库（不调用大模型），用于验证 RAG 效果。")
                        with gr.Row():
                            search_input = gr.Textbox(
                                label="检索关键词",
                                placeholder="输入关键词...",
                                scale=3,
                            )
                            top_k_slider = gr.Slider(
                                minimum=1,
                                maximum=10,
                                value=5,
                                step=1,
                                label="返回条数",
                                scale=1,
                            )
                        search_btn = gr.Button("🔍 检索", variant="secondary")
                        search_result = gr.Markdown(label="检索结果")

            # ---- Right: Sources ----
            with gr.Column(scale=1, min_width=280):
                gr.Markdown("### 📚 参考来源")
                sources_panel = gr.HTML(
                    _format_sources_html([]),
                    label="检索到的手册片段",
                )
                gr.Markdown(
                    """
                    ---
                    **说明**
                    - 相似度越高表示与问题越相关
                    - 回答基于以上参考资料生成
                    - 若无匹配内容将如实告知
                    """
                )

        gr.HTML(
            '<div class="app-footer">'
            "讯飞星火 T2 硬件助手 · RAG + Milvus + BGE · Powered by DataWhale Hello-Agents"
            "</div>"
        )

        # ---- Event bindings ----
        init_btn.click(
            init_assistant,
            outputs=[status_html, init_log, stats_panel],
        )

        for btn, question in zip(quick_btns, EXAMPLE_QUESTIONS[:4]):
            btn.click(lambda q=question: q, outputs=msg_input)

        send_btn.click(
            chat_respond,
            inputs=[msg_input, chatbot],
            outputs=[chatbot, sources_panel, stats_panel],
        ).then(lambda: "", outputs=msg_input)

        msg_input.submit(
            chat_respond,
            inputs=[msg_input, chatbot],
            outputs=[chatbot, sources_panel, stats_panel],
        ).then(lambda: "", outputs=msg_input)

        clear_btn.click(clear_chat, outputs=[chatbot, sources_panel])

        search_btn.click(
            search_only,
            inputs=[search_input, top_k_slider],
            outputs=[search_result, sources_panel],
        )
        search_input.submit(
            search_only,
            inputs=[search_input, top_k_slider],
            outputs=[search_result, sources_panel],
        )

    return demo


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=GRADIO_SERVER_PORT,
        share=False,
        show_error=True,
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="orange"),
        css=CUSTOM_CSS,
    )
