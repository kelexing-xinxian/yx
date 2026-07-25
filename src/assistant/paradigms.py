"""Agent paradigms: ReAct, Plan-and-Solve, Reflection.

Implements the three classic agent patterns using LangChain,
aligned with the Codes/02-langchain-agent-tutorial style.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

PARADIGM_LABELS = {
    "auto": "智能路由（快速 RAG / Agent）",
    "react": "ReAct（推理+行动）",
    "plan_solve": "Plan-and-Solve（先规划再执行）",
    "reflection": "Reflection（生成+反思优化）",
    "fallback": "降级 RAG",
}

SYSTEM_BASE = """你是科大讯飞硬件产品智能体，专门解答智能办公本、蓝牙耳机等硬件产品的使用问题。

你可以使用以下工具：
- search_knowledge_base：检索产品说明书知识库（优先使用）
- web_search：联网搜索互联网公开信息（知识库不足时使用）
- get_current_datetime：查询当前时间
- calculator：数学计算

回答要求：
1. 优先 search_knowledge_base；若知识库未覆盖用户所问产品或问题，必须调用 web_search 联网补充，不要只回复「资料中没有」
2. 不要编造说明书中不存在的操作步骤
3. 使用简洁友好的中文，步骤清晰，必要时用编号列表
4. 涉及充电、密码、恢复出厂等安全操作时提醒注意事项
5. 回答末尾简要注明参考来源（知识库文档 / 联网检索）"""


def _extract_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


def _final_answer_from_messages(messages: list) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            text = _extract_text(msg.content).strip()
            if text and not getattr(msg, "tool_calls", None):
                return text
            if text:
                return text
    return "未能生成有效回答，请稍后重试。"


def _collect_tool_trace(messages: list) -> list[dict[str, str]]:
    """Extract tool call / observation pairs for UI display."""
    trace: list[dict[str, str]] = []
    pending: dict[str, dict[str, str]] = {}

    for msg in messages:
        tool_calls = getattr(msg, "tool_calls", None) or []
        for tc in tool_calls:
            name = tc.get("name", "unknown") if isinstance(tc, dict) else getattr(tc, "name", "unknown")
            args = tc.get("args", {}) if isinstance(tc, dict) else getattr(tc, "args", {})
            tc_id = tc.get("id", "") if isinstance(tc, dict) else getattr(tc, "id", "")
            entry = {
                "tool": name,
                "input": json.dumps(args, ensure_ascii=False) if not isinstance(args, str) else args,
                "output": "",
            }
            if tc_id:
                pending[tc_id] = entry
            trace.append(entry)

        msg_type = getattr(msg, "type", "") or msg.__class__.__name__.lower()
        if msg_type in ("tool", "toolmessage") or msg.__class__.__name__ == "ToolMessage":
            tc_id = getattr(msg, "tool_call_id", "") or ""
            out = _extract_text(getattr(msg, "content", ""))[:400]
            if tc_id and tc_id in pending:
                pending[tc_id]["output"] = out
            elif trace:
                trace[-1]["output"] = out

    return trace


# ---------------------------------------------------------------------------
# ReAct
# ---------------------------------------------------------------------------

def run_react(
    llm: BaseChatModel,
    tools: list,
    question: str,
    *,
    history: list[dict[str, str]] | None = None,
    recursion_limit: int = 5,
    prefetched_kb: str | None = None,
) -> dict[str, Any]:
    """ReAct: Thought → Action → Observation loop via LangChain create_agent."""
    prefetch_hint = ""
    if prefetched_kb and prefetched_kb.strip():
        preview = prefetched_kb.strip()
        if len(preview) > 1800:
            preview = preview[:1800] + "…"
        prefetch_hint = (
            "\n\n已预检索知识库，请优先基于以下资料作答；"
            "除非明显不足，否则不要再次调用 search_knowledge_base：\n"
            f"{preview}"
        )

    agent = create_agent(
        llm,
        tools,
        system_prompt=SYSTEM_BASE
        + prefetch_hint
        + "\n\n请按 ReAct 方式工作：先思考需要哪些信息，再选择工具获取，观察结果后决定是否继续，最后给出完整回答。"
        + "\n重要：search_knowledge_base 对同一问题最多调用 1 次；已有足够资料后直接作答，不要重复检索。",
    )

    messages: list = []
    if history:
        for h in history[-6:]:
            role = h.get("role")
            content = h.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))
    messages.append(HumanMessage(content=question))

    result = agent.invoke(
        {"messages": messages},
        {"recursion_limit": recursion_limit},
    )
    out_messages = result.get("messages", [])
    answer = _final_answer_from_messages(out_messages)
    trace = _collect_tool_trace(out_messages)
    return {
        "answer": answer,
        "paradigm": "react",
        "trace": trace,
        "plan": [],
        "reflection": "",
    }


# ---------------------------------------------------------------------------
# Plan-and-Solve
# ---------------------------------------------------------------------------

_PLAN_PROMPT = """你是任务规划专家。针对用户关于硬件产品的问题，制定简明可执行的步骤计划。

可用工具：search_knowledge_base、web_search、get_current_datetime、calculator。

要求：
1. 输出严格 JSON 数组，不要 markdown 代码块，不要其他文字
2. 每步格式：{{"step": 序号, "action": "工具名或 reason", "query": "工具输入或推理要点", "goal": "本步目标"}}
3. 优先 search_knowledge_base；知识库可能不足时再安排 web_search
4. 步骤 2～5 步即可，最后一步 action 必须为 "synthesize"（综合作答，query 可为空）

用户问题：{question}
"""

_STEP_REASON_PROMPT = """根据已有信息完成推理步骤。

目标：{goal}
要点：{query}

已收集信息：
{context}

请给出本步结论（简洁中文，不超过200字）。"""

_SYNTHESIZE_PROMPT = """请根据以下执行过程，用中文完整回答用户问题。

用户问题：{question}

执行计划与结果：
{context}

回答要求：准确、步骤清晰；区分知识库与联网来源；安全相关操作需提醒注意。"""


def _parse_plan(raw: str) -> list[dict[str, Any]]:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and "steps" in data:
            return data["steps"]
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return [
        {"step": 1, "action": "search_knowledge_base", "query": "", "goal": "检索知识库"},
        {"step": 2, "action": "web_search", "query": "", "goal": "联网补充"},
        {"step": 3, "action": "synthesize", "query": "", "goal": "综合回答"},
    ]


def _invoke_tool_by_name(tools: list, name: str, query: str) -> str:
    tool_map = {t.name: t for t in tools}
    tool = tool_map.get(name)
    if tool is None:
        return f"未知工具：{name}"
    try:
        return str(tool.invoke(query if query else " "))
    except Exception as e:
        return f"工具 {name} 调用失败：{e}"


def run_plan_and_solve(
    llm: BaseChatModel,
    tools: list,
    question: str,
    *,
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Plan-and-Solve: plan steps first, then execute, then synthesize."""
    plan_msg = llm.invoke([HumanMessage(content=_PLAN_PROMPT.format(question=question))])
    plan = _parse_plan(_extract_text(plan_msg.content))

    # Fill empty queries with the original question
    for step in plan:
        if not step.get("query") and step.get("action") not in ("synthesize", "reason"):
            step["query"] = question

    collected: list[str] = []
    trace: list[dict[str, str]] = []

    for step in plan:
        action = (step.get("action") or "reason").strip()
        query = step.get("query") or question
        goal = step.get("goal") or ""
        step_no = step.get("step", "?")

        if action == "synthesize":
            break

        if action == "reason":
            reason_msg = llm.invoke(
                [
                    HumanMessage(
                        content=_STEP_REASON_PROMPT.format(
                            goal=goal,
                            query=query,
                            context="\n\n".join(collected) or "（暂无）",
                        )
                    )
                ]
            )
            observation = _extract_text(reason_msg.content)
            collected.append(f"[步骤{step_no} 推理] {observation}")
            trace.append({"tool": "reason", "input": query, "output": observation[:400]})
            continue

        observation = _invoke_tool_by_name(tools, action, query)
        collected.append(f"[步骤{step_no} {action}] 目标：{goal}\n结果：{observation}")
        trace.append({"tool": action, "input": query, "output": observation[:400]})

    hist_hint = ""
    if history:
        recent = history[-4:]
        hist_hint = "\n近期对话：\n" + "\n".join(
            f"{h.get('role')}: {h.get('content', '')[:120]}" for h in recent
        )

    synth = llm.invoke(
        [
            SystemMessage(content=SYSTEM_BASE),
            HumanMessage(
                content=_SYNTHESIZE_PROMPT.format(
                    question=question + hist_hint,
                    context="\n\n".join(collected) or "（未收集到额外信息）",
                )
            ),
        ]
    )
    answer = _extract_text(synth.content).strip()
    return {
        "answer": answer,
        "paradigm": "plan_solve",
        "trace": trace,
        "plan": plan,
        "reflection": "",
    }


# ---------------------------------------------------------------------------
# Reflection
# ---------------------------------------------------------------------------

_DRAFT_HINT = (
    "\n\n请先尽量完整作答。若知识库不足请主动联网搜索。"
    "本轮输出将作为初稿，之后会进行反思优化。"
)

_CRITIQUE_PROMPT = """你是严格的质检员。请评审以下硬件产品问答初稿。

用户问题：{question}

初稿：
{draft}

工具执行痕迹（摘要）：
{trace_summary}

请用 JSON 输出（不要代码块）：
{{
  "score": 1到10的整数,
  "issues": ["问题1", "问题2"],
  "needs_revision": true或false,
  "revision_focus": "若需修改，说明应补充/纠正什么"
}}

评审要点：是否准确、步骤是否可操作、是否混淆知识库与联网信息、安全提醒是否到位、有无编造内容。
"""

_REVISE_PROMPT = """请根据质检意见优化回答。

用户问题：{question}

初稿：
{draft}

质检意见：
{critique}

已有工具信息摘要：
{trace_summary}

请输出优化后的完整最终回答（中文，直接给用户看，不要提及「初稿」「质检」等过程词）。
"""


def run_reflection(
    llm: BaseChatModel,
    tools: list,
    question: str,
    *,
    history: list[dict[str, str]] | None = None,
    recursion_limit: int = 12,
    score_threshold: int = 7,
) -> dict[str, Any]:
    """Reflection: draft (ReAct) → critique → revise if needed."""
    draft_result = run_react(
        llm,
        tools,
        question + _DRAFT_HINT,
        history=history,
        recursion_limit=recursion_limit,
    )
    draft = draft_result["answer"]
    trace = draft_result["trace"]
    trace_summary = (
        "\n".join(f"- {t['tool']}: {t['input'][:80]} → {t['output'][:120]}" for t in trace)
        or "（未调用工具）"
    )

    critique_raw = _extract_text(
        llm.invoke(
            [
                HumanMessage(
                    content=_CRITIQUE_PROMPT.format(
                        question=question,
                        draft=draft,
                        trace_summary=trace_summary,
                    )
                )
            ]
        ).content
    )

    critique_data: dict[str, Any]
    try:
        cleaned = re.sub(r"^```(?:json)?\s*", "", critique_raw.strip())
        cleaned = re.sub(r"\s*```$", "", cleaned)
        critique_data = json.loads(cleaned)
    except json.JSONDecodeError:
        critique_data = {
            "score": 6,
            "issues": [critique_raw[:300]],
            "needs_revision": True,
            "revision_focus": "提升准确性与完整性",
        }

    score = int(critique_data.get("score") or 0)
    needs_revision = bool(critique_data.get("needs_revision", score < score_threshold))
    reflection_note = json.dumps(critique_data, ensure_ascii=False)

    if needs_revision or score < score_threshold:
        revised = _extract_text(
            llm.invoke(
                [
                    SystemMessage(content=SYSTEM_BASE),
                    HumanMessage(
                        content=_REVISE_PROMPT.format(
                            question=question,
                            draft=draft,
                            critique=reflection_note,
                            trace_summary=trace_summary,
                        )
                    ),
                ]
            ).content
        ).strip()
        answer = revised or draft
    else:
        answer = draft

    return {
        "answer": answer,
        "paradigm": "reflection",
        "trace": trace,
        "plan": [],
        "reflection": reflection_note,
        "draft": draft,
        "score": score,
    }


def run_paradigm(
    paradigm: str,
    llm: BaseChatModel,
    tools: list,
    question: str,
    *,
    history: list[dict[str, str]] | None = None,
    prefetched_kb: str | None = None,
) -> dict[str, Any]:
    """Dispatch to the selected agent paradigm."""
    key = (paradigm or "auto").strip().lower().replace("-", "_")
    if key in ("plan_and_solve", "plan-and-solve", "plansolve"):
        key = "plan_solve"
    if key == "auto":
        key = "react"
    if key == "plan_solve":
        return run_plan_and_solve(llm, tools, question, history=history)
    if key == "reflection":
        return run_reflection(llm, tools, question, history=history)
    return run_react(llm, tools, question, history=history, prefetched_kb=prefetched_kb)
