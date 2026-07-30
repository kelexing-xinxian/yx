"""Hardware Q&A assistant: LangChain agents + RAG + web search."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from datetime import datetime
from typing import Any

from config.settings import AGENT_CHAT_MAX_TOKENS, AGENT_HYBRID_WEB_ENABLED
from src.assistant.constants import PARADIGM_LABELS
from src.assistant.langchain_llm import get_chat_llm
from src.assistant.paradigms import run_paradigm
from src.assistant.router import needs_web_search, should_supplement_with_web, should_use_fast_rag
from src.assistant.tools import build_hardware_tools
from src.llm.deepseek_client import DeepSeekClient
from src.memory.conversation_memory import ConversationMemory
from src.rag.retriever import RAGRetriever
from src.storage.document_catalog import DocumentCatalog

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是科大讯飞硬件产品智能体，专门解答智能办公本、蓝牙耳机等硬件产品的使用问题。

你可以获得两类资料：知识库检索片段、联网搜索摘要。

回答要求：
1. 优先基于知识库片段回答；若知识库未覆盖用户所问产品或问题，必须结合联网搜索结果作答，不要仅回复「资料中没有」
2. 联网信息请注明为「联网检索」来源；知识库信息注明文档或章节
3. 不要编造说明书中不存在的具体操作步骤
4. 使用简洁、友好的中文，步骤清晰，必要时使用编号列表
5. 涉及安全操作（充电、密码、恢复出厂等）时务必提醒注意事项"""


class HardwareAssistant:
    """LangChain-powered hardware assistant with smart routing and networked tools."""

    def __init__(
        self,
        user_id: str = "default",
        *,
        retriever: RAGRetriever | None = None,
        catalog: DocumentCatalog | None = None,
    ) -> None:
        self.user_id = user_id
        self.session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.memory = ConversationMemory(self.session_id, user_id=user_id)
        self.retriever = retriever or RAGRetriever()
        self.catalog = catalog or DocumentCatalog()
        self.llm_client = DeepSeekClient()
        self._chat_llm = None
        self._last_retrieval_chunks: list[dict[str, Any]] = []
        self._kb_cache: dict[str, tuple[str, list[dict[str, Any]]]] = {}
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
        self._kb_cache.clear()

    def prewarm(self) -> None:
        """Load vector store and embedding model to reduce first-query latency."""
        try:
            self.retriever.store.count()
            embedder = self.retriever.embedder
            embedder.encode_queries(["预热检索"])
            logger.info("HardwareAssistant prewarm complete")
        except Exception as e:
            logger.warning("Prewarm skipped: %s", e)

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

    def _search_cache_key(self, query: str) -> tuple[Any, ...]:
        opts = self._retrieval_opts
        doc_ids = opts.get("document_ids") or []
        return (
            query.strip().lower(),
            opts.get("strategy"),
            int(opts.get("top_k", 5)),
            bool(opts.get("rerank", False)),
            tuple(sorted(doc_ids)),
        )

    def _search_kb(self, query: str) -> tuple[str, list[dict[str, Any]]]:
        cache_key = self._search_cache_key(query)
        if cache_key in self._kb_cache:
            context, chunks = self._kb_cache[cache_key]
            self._last_retrieval_chunks = list(chunks)
            return context, chunks

        opts = self._retrieval_opts
        context, chunks = self.retriever.retrieve_and_build_context(
            query.strip(),
            top_k=int(opts.get("top_k", 5)),
            document_ids=opts.get("document_ids"),
            strategy=opts.get("strategy", "standard"),
            rerank=bool(opts.get("rerank", False)),
        )
        if chunks:
            merged = {id(c): c for c in self._last_retrieval_chunks}
            for c in chunks:
                merged[id(c)] = c
            self._last_retrieval_chunks = list(merged.values())[: max(10, int(opts.get("top_k", 5)))]
        if cache_key:
            self._kb_cache[cache_key] = (context, list(chunks))
            if len(self._kb_cache) > 64:
                self._kb_cache.pop(next(iter(self._kb_cache)))
        return context, chunks

    @staticmethod
    def _kb_trace_entry(question: str, context: str) -> dict[str, str]:
        return {
            "tool": "search_knowledge_base",
            "input": question.strip(),
            "output": (context[:400] + "…") if len(context) > 400 else context,
        }

    def _stream_llm_answer(self, messages: list[dict[str, str]]) -> Iterator[str]:
        try:
            yield from self.llm_client.chat_stream(messages, max_tokens=AGENT_CHAT_MAX_TOKENS)
        except Exception as e:
            logger.error("Streaming LLM failed: %s", e)
            yield f"⚠️ 模型调用失败：{e}"

    def _build_rag_messages(
        self,
        question: str,
        context: str,
        *,
        use_memory: bool,
        category: str | None,
        scope_ids: list[str] | None,
    ) -> list[dict[str, str]]:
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
        return messages

    def _build_hybrid_messages(
        self,
        question: str,
        kb_context: str,
        web_context: str,
        *,
        use_memory: bool,
        category: str | None,
        scope_ids: list[str] | None,
        kb_weak: bool,
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if use_memory:
            for msg in self.memory.get_recent(limit=6):
                messages.append(msg)

        scope_hint = ""
        if category and category != "全部":
            scope_hint = f"（检索范围：{category}）"
        elif scope_ids:
            scope_hint = f"（检索范围：{len(scope_ids)} 篇文档）"

        parts: list[str] = []
        if kb_context.strip() and not kb_weak:
            parts.append(f"参考资料（知识库）{scope_hint}：\n{kb_context}")
        elif kb_context.strip():
            parts.append(
                f"知识库检索{scope_hint}未找到与用户问题直接相关的内容，以下为弱相关片段（仅供参考）：\n{kb_context}"
            )
        if web_context.strip():
            parts.append(f"参考资料（联网检索）：\n{web_context}")

        user_content = "\n\n".join(parts)
        user_content += (
            f"\n\n用户问题：{question.strip()}\n\n"
            "请回答用户问题。若知识库未覆盖，必须基于联网检索结果作答；"
            "不要只回复「资料中没有」而不使用联网内容。注明信息来源（知识库/联网）。"
        )
        messages.append({"role": "user", "content": user_content})
        return messages

    def _fast_rag_answer(
        self,
        question: str,
        context: str,
        chunks: list[dict[str, Any]],
        *,
        use_memory: bool,
        category: str | None,
        scope_ids: list[str] | None,
    ) -> dict[str, Any]:
        """Single retrieval + single LLM call — fastest path for manual Q&A."""
        messages = self._build_rag_messages(
            question, context, use_memory=use_memory, category=category, scope_ids=scope_ids
        )
        try:
            answer = self.llm_client.chat(messages, max_tokens=AGENT_CHAT_MAX_TOKENS)
        except Exception as e:
            answer = f"⚠️ 模型调用失败：{e}\n\n以下是检索到的相关内容，供参考：\n\n{context}"
            logger.error("Fast RAG LLM failed: %s", e)

        top_score = 0.0
        if chunks:
            top_score = float(chunks[0].get("relevance_score", chunks[0].get("score", 0)) or 0)

        return {
            "answer": answer,
            "sources": self._format_sources(chunks),
            "context": context,
            "question": question.strip(),
            "paradigm": "auto",
            "paradigm_label": PARADIGM_LABELS["auto"] + f" · 快速 RAG（{top_score:.2f}）",
            "trace": [
                {
                    "tool": "search_knowledge_base",
                    "input": question.strip(),
                    "output": (context[:400] + "…") if len(context) > 400 else context,
                }
            ],
            "plan": [],
            "reflection": "",
        }

    def _hybrid_kb_web_answer(
        self,
        question: str,
        context: str,
        chunks: list[dict[str, Any]],
        *,
        use_memory: bool,
        category: str | None,
        scope_ids: list[str] | None,
    ) -> dict[str, Any]:
        """Single KB retrieval + optional web search + single LLM call."""
        from src.assistant.tools import _run_duckduckgo_search

        web_context = ""
        trace: list[dict[str, str]] = [
            {
                "tool": "search_knowledge_base",
                "input": question.strip(),
                "output": (context[:400] + "…") if len(context) > 400 else context,
            }
        ]
        try:
            web_context = _run_duckduckgo_search(question.strip())
            trace.append(
                {
                    "tool": "web_search",
                    "input": question.strip(),
                    "output": (web_context[:400] + "…") if len(web_context) > 400 else web_context,
                }
            )
        except Exception as e:
            web_context = f"联网搜索暂时不可用：{e}"
            trace.append({"tool": "web_search", "input": question.strip(), "output": web_context[:400]})

        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if use_memory:
            for msg in self.memory.get_recent(limit=6):
                messages.append(msg)

        scope_hint = ""
        if category and category != "全部":
            scope_hint = f"（检索范围：{category}）"
        elif scope_ids:
            scope_hint = f"（检索范围：{len(scope_ids)} 篇文档）"

        user_content = f"参考资料（知识库）{scope_hint}：\n{context}\n\n"
        if web_context.strip():
            user_content += f"参考资料（联网）：\n{web_context}\n\n"
        user_content += (
            f"用户问题：{question.strip()}\n\n"
            "请综合知识库与联网资料回答。知识库内容优先；联网信息请注明来源类型，不要编造操作步骤。"
        )
        messages.append({"role": "user", "content": user_content})

        try:
            answer = self.llm_client.chat(messages, max_tokens=AGENT_CHAT_MAX_TOKENS)
        except Exception as e:
            answer = f"⚠️ 模型调用失败：{e}\n\n以下是检索到的相关内容，供参考：\n\n{context}"
            logger.error("Hybrid RAG LLM failed: %s", e)

        top_score = 0.0
        if chunks:
            top_score = float(chunks[0].get("relevance_score", chunks[0].get("score", 0)) or 0)

        return {
            "answer": answer,
            "sources": self._format_sources(chunks),
            "context": context,
            "question": question.strip(),
            "paradigm": "auto",
            "paradigm_label": PARADIGM_LABELS["auto"] + f" · 混合检索（KB {top_score:.2f} + 联网）",
            "trace": trace,
            "plan": [],
            "reflection": "",
        }

    def _fallback_rag_answer(
        self,
        question: str,
        *,
        use_memory: bool,
        category: str | None,
        scope_ids: list[str] | None,
        error: str | None = None,
    ) -> dict[str, Any]:
        """Legacy RAG-only path when agent execution fails."""
        context, chunks = self._search_kb(question)
        self._last_retrieval_chunks = chunks
        messages = self._build_rag_messages(
            question, context, use_memory=use_memory, category=category, scope_ids=scope_ids
        )

        try:
            answer = self.llm_client.chat(messages, max_tokens=AGENT_CHAT_MAX_TOKENS)
        except Exception as e:
            answer = f"⚠️ 模型调用失败：{e}\n\n以下是检索到的相关内容，供参考：\n\n{context}"
            logger.error("Fallback LLM failed: %s", e)

        trace = []
        if error:
            trace.append({"tool": "agent_error", "input": question.strip(), "output": error[:400]})

        return {
            "answer": answer,
            "sources": self._format_sources(chunks),
            "context": context,
            "question": question.strip(),
            "paradigm": "fallback",
            "paradigm_label": PARADIGM_LABELS.get("fallback", "降级 RAG"),
            "trace": trace,
            "plan": [],
            "reflection": error or "",
        }

    @staticmethod
    def _format_sources(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "document_id": c.get("document_id", ""),
                "heading": c.get("heading_path", c.get("heading", "")),
                "content": (c.get("content") or "")[:280],
                "full_content": c.get("content") or "",
                "score": c.get("score", 0),
                "relevance_score": c.get("relevance_score", c.get("score", 0)),
                "reranked": bool(c.get("reranked")),
            }
            for c in chunks
        ]

    def _finalize(
        self,
        result: dict[str, Any],
        question: str,
        *,
        use_memory: bool,
        requested_paradigm: str,
    ) -> dict[str, Any]:
        chunks = self._last_retrieval_chunks
        if not chunks:
            try:
                _, chunks = self._search_kb(question.strip())
            except Exception:
                chunks = []

        trace = result.get("trace") or []
        if any(t.get("tool") == "web_search" for t in trace):
            self.stats["web_search_used"] += 1

        paradigm_key = result.get("paradigm", requested_paradigm)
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
            "context": "\n\n".join(context_parts) or result.get("context", ""),
            "question": question.strip(),
            "paradigm": paradigm_key,
            "paradigm_label": result.get("paradigm_label")
            or PARADIGM_LABELS.get(paradigm_key, paradigm_key),
            "trace": trace,
            "plan": result.get("plan") or [],
            "reflection": result.get("reflection") or "",
            "score": result.get("score"),
        }

    def ask(
        self,
        question: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
        category: str | None = None,
        strategy: str = "standard",
        rerank: bool = False,
        use_memory: bool = True,
        paradigm: str = "auto",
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

        final: dict[str, Any] | None = None
        for event in self.ask_stream(
            question,
            top_k=top_k,
            document_ids=document_ids,
            category=category,
            strategy=strategy,
            rerank=rerank,
            use_memory=use_memory,
            paradigm=paradigm,
            enable_web=enable_web,
        ):
            if event.get("event") == "done":
                final = event.get("result")
        return final or {
            "answer": "未能生成回答，请重试。",
            "sources": [],
            "context": "",
            "question": question.strip(),
            "paradigm": paradigm,
            "paradigm_label": PARADIGM_LABELS.get(paradigm, paradigm),
            "trace": [],
            "plan": [],
            "reflection": "",
        }

    def ask_stream(
        self,
        question: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
        category: str | None = None,
        strategy: str = "standard",
        rerank: bool = False,
        use_memory: bool = True,
        paradigm: str = "auto",
        enable_web: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Stream assistant progress: retrieval → optional status → tokens → done."""
        empty = {
            "answer": "请输入您的问题。",
            "sources": [],
            "context": "",
            "paradigm": paradigm,
            "paradigm_label": PARADIGM_LABELS.get(paradigm, paradigm),
            "trace": [],
            "plan": [],
            "reflection": "",
        }
        if not question.strip():
            yield {"event": "done", "result": empty}
            return

        if not DeepSeekClient.is_configured():
            yield {
                "event": "done",
                "result": {
                    **empty,
                    "answer": "⚠️ DeepSeek API 未配置。请在 `.env` 中设置 `DEEPSEEK_API_KEY` 后重启服务。",
                },
            }
            return

        scope_ids = self._resolve_scope(document_ids, category)
        self._retrieval_opts = {
            "top_k": top_k,
            "document_ids": scope_ids,
            "strategy": strategy,
            "rerank": rerank,
        }
        self._last_retrieval_chunks = []

        history = self.memory.get_recent(limit=6) if use_memory else []
        paradigm_key = (paradigm or "auto").strip().lower()
        prefetched_kb = ""
        q = question.strip()

        def _emit_retrieval(context: str, chunks: list[dict[str, Any]], retrieval_ms: float, label: str):
            trace = [self._kb_trace_entry(q, context)]
            yield {
                "event": "retrieval",
                "sources": self._format_sources(chunks),
                "trace": trace,
                "retrieval_ms": retrieval_ms,
                "paradigm_label": label,
            }

        def _stream_to_result(
            messages: list[dict[str, str]],
            *,
            paradigm_name: str,
            paradigm_label: str,
            trace: list[dict[str, str]],
            context: str,
            chunks: list[dict[str, Any]],
        ) -> Iterator[dict[str, Any]]:
            yield {"event": "status", "message": "生成回答中…"}
            parts: list[str] = []
            for token in self._stream_llm_answer(messages):
                parts.append(token)
                yield {"event": "token", "text": token}
            draft = {
                "answer": "".join(parts),
                "sources": self._format_sources(chunks),
                "context": context,
                "question": q,
                "paradigm": paradigm_name,
                "paradigm_label": paradigm_label,
                "trace": trace,
                "plan": [],
                "reflection": "",
            }
            yield {"event": "done", "result": self._finalize(draft, q, use_memory=use_memory, requested_paradigm=paradigm_key)}

        if paradigm_key == "auto":
            t0 = time.time()
            context, chunks = self._search_kb(q)
            prefetched_kb = context
            self._last_retrieval_chunks = chunks
            retrieval_ms = (time.time() - t0) * 1000
            top_score = float(chunks[0].get("relevance_score", chunks[0].get("score", 0)) or 0) if chunks else 0.0

            yield from _emit_retrieval(
                context, chunks, retrieval_ms,
                PARADIGM_LABELS["auto"] + f" · 检索完成（{top_score:.2f}）",
            )

            if should_use_fast_rag(question, chunks, enable_web=enable_web):
                messages = self._build_rag_messages(
                    q, context, use_memory=use_memory, category=category, scope_ids=scope_ids,
                )
                label = PARADIGM_LABELS["auto"] + f" · 快速 RAG（{top_score:.2f}）"
                trace = [self._kb_trace_entry(q, context)]
                yield from _stream_to_result(
                    messages,
                    paradigm_name="auto",
                    paradigm_label=label,
                    trace=trace,
                    context=context,
                    chunks=chunks,
                )
                return

            if AGENT_HYBRID_WEB_ENABLED and should_supplement_with_web(
                question, chunks, enable_web=enable_web,
            ):
                yield {"event": "status", "message": "知识库未命中，联网搜索中…"}
                from src.assistant.tools import _run_duckduckgo_search

                trace: list[dict[str, str]] = []
                if chunks:
                    trace.append(self._kb_trace_entry(q, context))
                try:
                    web_context = _run_duckduckgo_search(q)
                    trace.append({
                        "tool": "web_search",
                        "input": q,
                        "output": (web_context[:400] + "…") if len(web_context) > 400 else web_context,
                    })
                except Exception as e:
                    web_context = f"联网搜索暂时不可用：{e}"
                    trace.append({"tool": "web_search", "input": q, "output": web_context[:400]})

                kb_weak = not chunks or not should_use_fast_rag(question, chunks, enable_web=False)
                if kb_weak:
                    label = PARADIGM_LABELS["auto"] + " · 联网检索"
                else:
                    label = PARADIGM_LABELS["auto"] + f" · 混合检索（KB {top_score:.2f} + 联网）"

                yield {
                    "event": "retrieval",
                    "sources": self._format_sources(chunks),
                    "trace": trace,
                    "retrieval_ms": retrieval_ms,
                    "paradigm_label": label,
                }

                messages = self._build_hybrid_messages(
                    q,
                    context if chunks else "",
                    web_context,
                    use_memory=use_memory,
                    category=category,
                    scope_ids=scope_ids,
                    kb_weak=kb_weak,
                )
                yield from _stream_to_result(
                    messages,
                    paradigm_name="auto",
                    paradigm_label=label,
                    trace=trace,
                    context=context,
                    chunks=chunks,
                )
                return

            agent_paradigm = "react"
        else:
            agent_paradigm = paradigm_key
            if not prefetched_kb:
                t0 = time.time()
                context, chunks = self._search_kb(q)
                prefetched_kb = context
                self._last_retrieval_chunks = chunks
                retrieval_ms = (time.time() - t0) * 1000
                yield from _emit_retrieval(
                    context, chunks, retrieval_ms,
                    PARADIGM_LABELS.get(paradigm_key, paradigm_key),
                )

        tools = build_hardware_tools(self._search_kb)
        if not enable_web:
            tools = [t for t in tools if getattr(t, "name", "") != "web_search"]

        yield {"event": "status", "message": "Agent 思考中…"}
        try:
            result = run_paradigm(
                agent_paradigm,
                self._get_chat_llm(),
                tools,
                q,
                history=history,
                prefetched_kb=prefetched_kb or None,
            )
            if paradigm_key == "auto":
                result["paradigm"] = "auto"
                result["paradigm_label"] = (
                    PARADIGM_LABELS["auto"] + " · " + PARADIGM_LABELS.get(result.get("paradigm", "react"), "Agent")
                )
        except Exception as e:
            logger.exception("Agent paradigm failed, falling back to RAG: %s", e)
            result = self._fallback_rag_answer(
                q,
                use_memory=use_memory,
                category=category,
                scope_ids=scope_ids,
                error=str(e),
            )
            self.memory.add("user", q)
            self.memory.add(
                "assistant",
                result["answer"],
                metadata={"sources": len(result.get("sources", [])), "paradigm": "fallback"},
            )
            self.stats["questions_asked"] += 1
            yield {"event": "done", "result": result}
            return

        yield {"event": "done", "result": self._finalize(result, q, use_memory=use_memory, requested_paradigm=paradigm_key)}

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
