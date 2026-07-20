"""Hardware Q&A assistant: LangChain agents + RAG + web search.

Supports three agent paradigms:
  - ReAct (Reasoning and Acting)
  - Plan-and-Solve
  - Reflection
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from src.assistant.langchain_llm import get_chat_llm
from src.assistant.paradigms import PARADIGM_LABELS, run_paradigm
from src.assistant.tools import build_hardware_tools
from src.llm.deepseek_client import DeepSeekClient
from src.memory.conversation_memory import ConversationMemory
from src.rag.retriever import RAGRetriever
from src.storage.document_catalog import DocumentCatalog

logger = logging.getLogger(__name__)

# Kept for backward-compatible fallback when LangChain path is unavailable
SYSTEM_PROMPT = """你是科大讯飞硬件产品智能体，专门解答智能办公本、蓝牙耳机等硬件产品的使用问题。

你的职责是根据知识库检索到的参考资料，准确、清晰地回答用户问题。

回答要求：
1. 优先基于提供的参考资料回答，不要编造资料中不存在的内容
2. 如果参考资料不足以回答，请明确说明并给出合理建议
3. 使用简洁、友好的中文，步骤清晰，必要时使用编号列表
4. 涉及安全操作（充电、密码、恢复出厂等）时务必提醒注意事项
5. 回答末尾简要注明参考文档或章节（如有）"""


class HardwareAssistant:
    """LangChain-powered hardware assistant with networked tools and agent paradigms."""

    def __init__(self, user_id: str = "default") -> None:
        self.user_id = user_id
        self.session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.memory = ConversationMemory(self.session_id, user_id=user_id)
        self.retriever = RAGRetriever()
        self.catalog = DocumentCatalog()
        self.llm_client = DeepSeekClient()
        self._chat_llm = None
        self._last_retrieval_chunks: list[dict[str, Any]] = []
        self._retrieval_opts: dict[str, Any] = {
            "top_k": 5,
            "document_ids": None,
            "strategy": "standard",
            "rerank": False,
        }
        self.stats: dict[str, Any] = {
            "session_start": datetime.now(),
            "questions_asked": 0,
            "paradigm_usage": {k: 0 for k in PARADIGM_LABELS},
            "web_search_used": 0,
        }

    def reset_session(self) -> None:
        self.session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.memory = ConversationMemory(self.session_id, user_id=self.user_id)
        self.stats["session_start"] = datetime.now()
        self.stats["questions_asked"] = 0
        self.stats["paradigm_usage"] = {k: 0 for k in PARADIGM_LABELS}
        self.stats["web_search_used"] = 0
        self._last_retrieval_chunks = []

    def _get_chat_llm(self):
        if self._chat_llm is None:
            self._chat_llm = get_chat_llm(temperature=0.0)
        return self._chat_llm

    def _resolve_scope(
        self,
        document_ids: list[str] | None,
        category: str | None,
    ) -> list[str] | None:
        scope_ids = document_ids
        if category and category != "全部":
            cat_ids = self.catalog.get_document_ids_by_category(category)
            if cat_ids:
                scope_ids = (
                    cat_ids if not document_ids else list(set(document_ids) & set(cat_ids))
                )
        return scope_ids

    def _search_kb(self, query: str) -> tuple[str, list[dict[str, Any]]]:
        opts = self._retrieval_opts
        context, chunks = self.retriever.retrieve_and_build_context(
            query.strip(),
            top_k=int(opts.get("top_k", 5)),
            document_ids=opts.get("document_ids"),
            strategy=opts.get("strategy", "standard"),
            rerank=bool(opts.get("rerank", False)),
        )
        # Keep the best chunks across multi-tool turns for citation UI
        if chunks:
            merged = {id(c): c for c in self._last_retrieval_chunks}
            for c in chunks:
                merged[id(c)] = c
            self._last_retrieval_chunks = list(merged.values())[: max(10, int(opts.get("top_k", 5)))]
        return context, chunks

    def _fallback_rag_answer(
        self,
        question: str,
        *,
        use_memory: bool,
        category: str | None,
        scope_ids: list[str] | None,
    ) -> dict[str, Any]:
        """Legacy RAG-only path when agent execution fails."""
        context, chunks = self._search_kb(question)
        self._last_retrieval_chunks = chunks

        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if use_memory:
            for msg in self.memory.get_recent(limit=6):
                messages.append(msg)

        scope_hint = ""
        if category and category != "全部":
            scope_hint = f"（检索范围：{category}）"
        elif scope_ids:
            scope_hint = f"（检索范围：{len(scope_ids)} 篇文档）"

        user_content = (
            f"参考资料{scope_hint}：\n{context}\n\n"
            f"用户问题：{question.strip()}\n\n"
            "请根据参考资料回答用户问题。若资料中没有相关信息，请如实说明。"
        )
        messages.append({"role": "user", "content": user_content})

        try:
            answer = self.llm_client.chat(messages)
        except Exception as e:
            answer = f"⚠️ 模型调用失败：{e}\n\n以下是检索到的相关内容，供参考：\n\n{context}"
            logger.error("Fallback LLM failed: %s", e)

        return {
            "answer": answer,
            "sources": self._format_sources(chunks),
            "context": context,
            "question": question.strip(),
            "paradigm": "fallback",
            "paradigm_label": "降级 RAG",
            "trace": [],
            "plan": [],
            "reflection": "",
        }

    @staticmethod
    def _format_sources(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "document_id": c.get("document_id", ""),
                "heading": c.get("heading_path", ""),
                "content": (c.get("content") or "")[:150],
                "score": c.get("score", 0),
                "relevance_score": c.get("relevance_score", c.get("score", 0)),
            }
            for c in chunks
        ]

    def ask(
        self,
        question: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
        category: str | None = None,
        strategy: str = "standard",
        rerank: bool = False,
        use_memory: bool = True,
        paradigm: str = "react",
        enable_web: bool = True,
    ) -> dict[str, Any]:
        if not question.strip():
            return {
                "answer": "请输入您的问题。",
                "sources": [],
                "context": "",
                "paradigm": paradigm,
                "paradigm_label": PARADIGM_LABELS.get(paradigm, paradigm),
                "trace": [],
                "plan": [],
                "reflection": "",
            }

        if not DeepSeekClient.is_configured():
            return {
                "answer": "⚠️ DeepSeek API 未配置。请在 `.env` 中设置 `DEEPSEEK_API_KEY` 后重启服务。",
                "sources": [],
                "context": "",
                "paradigm": paradigm,
                "paradigm_label": PARADIGM_LABELS.get(paradigm, paradigm),
                "trace": [],
                "plan": [],
                "reflection": "",
            }

        scope_ids = self._resolve_scope(document_ids, category)
        self._retrieval_opts = {
            "top_k": top_k,
            "document_ids": scope_ids,
            "strategy": strategy,
            "rerank": rerank,
        }
        self._last_retrieval_chunks = []

        history = self.memory.get_recent(limit=6) if use_memory else []
        tools = build_hardware_tools(self._search_kb)
        if not enable_web:
            tools = [t for t in tools if getattr(t, "name", "") != "web_search"]

        try:
            result = run_paradigm(
                paradigm,
                self._get_chat_llm(),
                tools,
                question.strip(),
                history=history,
            )
        except Exception as e:
            logger.exception("Agent paradigm failed, falling back to RAG: %s", e)
            result = self._fallback_rag_answer(
                question.strip(),
                use_memory=use_memory,
                category=category,
                scope_ids=scope_ids,
            )
            self.memory.add("user", question.strip())
            self.memory.add(
                "assistant",
                result["answer"],
                metadata={"sources": len(result.get("sources", [])), "paradigm": "fallback"},
            )
            self.stats["questions_asked"] += 1
            return result

        chunks = self._last_retrieval_chunks
        # If agent never called KB tool, still try a light retrieval for citations
        if not chunks:
            try:
                _, chunks = self._search_kb(question.strip())
            except Exception:
                chunks = []

        trace = result.get("trace") or []
        if any(t.get("tool") == "web_search" for t in trace):
            self.stats["web_search_used"] += 1

        paradigm_key = result.get("paradigm", paradigm)
        if paradigm_key in self.stats["paradigm_usage"]:
            self.stats["paradigm_usage"][paradigm_key] += 1

        answer = result.get("answer") or ""
        self.memory.add("user", question.strip())
        self.memory.add(
            "assistant",
            answer,
            metadata={
                "sources": len(chunks),
                "paradigm": paradigm_key,
                "tools": [t.get("tool") for t in trace],
            },
        )
        self.stats["questions_asked"] += 1

        context_parts = [t.get("output", "") for t in trace if t.get("tool") == "search_knowledge_base"]
        return {
            "answer": answer,
            "sources": self._format_sources(chunks),
            "context": "\n\n".join(context_parts),
            "question": question.strip(),
            "paradigm": paradigm_key,
            "paradigm_label": PARADIGM_LABELS.get(paradigm_key, paradigm_key),
            "trace": trace,
            "plan": result.get("plan") or [],
            "reflection": result.get("reflection") or "",
            "score": result.get("score"),
        }

    def get_stats(self) -> dict[str, Any]:
        duration = (datetime.now() - self.stats["session_start"]).total_seconds()
        mem = self.memory.summary()
        kb_count = self.retriever.store.count()
        return {
            "会话时长": f"{duration:.0f}秒",
            "提问次数": self.stats["questions_asked"],
            "知识库条目": kb_count,
            "DeepSeek": "已配置" if DeepSeekClient.is_configured() else "未配置",
            "联网搜索次数": self.stats["web_search_used"],
            "范式使用": self.stats["paradigm_usage"],
            "会话ID": self.session_id,
            **mem,
        }
