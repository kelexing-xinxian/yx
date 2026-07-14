"""T2 hardware assistant powered by RAG + Xunfei Spark."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from src.llm.spark_client import SparkClient, SparkError
from src.memory.conversation_memory import ConversationMemory
from src.rag.retriever import RAGRetriever

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是讯飞星火智能办公本 T2 的硬件使用助手。你的职责是根据用户手册内容，准确、清晰地回答用户关于设备操作、功能设置、故障排查等方面的问题。

回答要求：
1. 优先基于提供的参考资料回答，不要编造手册中不存在的内容
2. 如果参考资料不足以回答，请明确说明并给出合理建议
3. 使用简洁、友好的中文，步骤清晰，必要时使用编号列表
4. 涉及安全操作（充电、密码、恢复出厂等）时务必提醒注意事项
5. 回答末尾注明参考章节（如有）"""


class HardwareAssistant:
    """Intelligent hardware Q&A assistant: RAG retrieval + Spark generation."""

    def __init__(self, user_id: str = "default") -> None:
        self.user_id = user_id
        self.session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.memory = ConversationMemory(self.session_id, user_id=user_id)
        self.retriever = RAGRetriever()
        self.llm = SparkClient()
        self.current_document: str | None = "T2使用说明书"
        self.stats: dict[str, Any] = {
            "session_start": datetime.now(),
            "questions_asked": 0,
            "documents_loaded": 1,
        }

    def ask(
        self,
        question: str,
        top_k: int = 5,
        use_memory: bool = True,
    ) -> dict[str, Any]:
        """Answer a user question using RAG + Spark."""
        if not question.strip():
            return {"answer": "请输入您的问题。", "sources": [], "context": ""}

        self.memory.add("user", question)

        context, chunks = self.retriever.retrieve_and_build_context(question, top_k=top_k)

        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

        if use_memory:
            for msg in self.memory.get_recent(limit=6):
                if msg["role"] in ("user", "assistant"):
                    messages.append(msg)

        user_content = (
            f"参考资料：\n{context}\n\n"
            f"用户问题：{question}\n\n"
            "请根据参考资料回答用户问题。若资料中没有相关信息，请如实说明。"
        )
        messages.append({"role": "user", "content": user_content})

        try:
            answer = self.llm.chat(messages)
        except SparkError as e:
            answer = f"⚠️ 星火大模型调用失败：{e}\n\n以下是检索到的相关内容，供参考：\n\n{context}"
            logger.error("Spark API failed: %s", e)

        self.memory.add("assistant", answer, metadata={"sources": len(chunks)})
        self.stats["questions_asked"] += 1

        sources = [
            {
                "heading": c.get("heading_path", ""),
                "content": (c.get("content") or "")[:150],
                "score": c.get("score", 0),
            }
            for c in chunks
        ]

        return {
            "answer": answer,
            "sources": sources,
            "context": context,
            "question": question,
        }

    def ask_stream(self, question: str, top_k: int = 5):
        """Stream answer tokens. Yields (token, is_done, metadata)."""
        context, chunks = self.retriever.retrieve_and_build_context(question, top_k=top_k)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"参考资料：\n{context}\n\n"
                    f"用户问题：{question}\n\n"
                    "请根据参考资料回答用户问题。"
                ),
            },
        ]

        metadata = {
            "sources": [
                {"heading": c.get("heading_path", ""), "score": c.get("score", 0)}
                for c in chunks
            ],
            "context": context,
        }

        full_answer = ""
        try:
            for token in self.llm.chat_stream(messages):
                full_answer += token
                yield token, False, metadata
        except SparkError as e:
            err_msg = f"⚠️ 星火大模型调用失败：{e}"
            yield err_msg, True, metadata
            return

        self.memory.add("user", question)
        self.memory.add("assistant", full_answer)
        self.stats["questions_asked"] += 1
        yield "", True, metadata

    def get_stats(self) -> dict[str, Any]:
        """Return session statistics."""
        duration = (datetime.now() - self.stats["session_start"]).total_seconds()
        mem = self.memory.summary()
        kb_count = self.retriever.store.count()
        return {
            "会话时长": f"{duration:.0f}秒",
            "提问次数": self.stats["questions_asked"],
            "知识库条目": kb_count,
            "当前文档": self.current_document or "未加载",
            "会话ID": self.session_id,
            **mem,
        }

    def recall(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Search conversation history."""
        return self.memory.search(query, limit=limit)
