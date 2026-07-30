"""LangGraph StateGraph for multi-agent orchestration.

Implements the Hierarchical Supervisor pattern:
- Orchestrator is the supervisor node
- 4 worker agents (retrieval, vision, content, audio) execute tasks
- Conditional edges route between orchestrator and workers
- Workers always return to orchestrator for next-step decision
"""

from __future__ import annotations

import logging
from typing import Any

from langgraph.graph import END, StateGraph

from src.multiagent.state import MultiAgentState, create_initial_state

logger = logging.getLogger(__name__)


def orchestrator_node(state: MultiAgentState) -> MultiAgentState:
    """Orchestrator node: handles intent analysis, completeness assessment, and result merging.

    This node is called at the beginning and after each agent completes.
    It determines what phase we're in and what to do next.
    """
    from src.multiagent.orchestrator import (
        analyze_intent,
        assess_completeness,
        merge_results,
    )

    phase = state.get("current_phase", "init")

    if phase == "init":
        # First call: analyze intent
        state = analyze_intent(state)
    elif phase == "retrieval_done":
        # After retrieval: assess completeness
        state["iteration_count"] = state.get("iteration_count", 0) + 1
        state = assess_completeness(state)
    elif phase in ("vision_done", "content_done", "audio_done"):
        # Check if we need to continue to next agent or finish
        modalities = state.get("requested_modalities", ["text"])

        if phase == "vision_done":
            # After vision, go to content
            pass
        elif phase == "content_done":
            # After content, check if audio needed
            if "audio" not in modalities:
                state = merge_results(state)
        elif phase == "audio_done":
            state = merge_results(state)

    return state


def retrieval_node(state: MultiAgentState) -> MultiAgentState:
    """Retrieval agent node."""
    from src.multiagent.agents.retrieval_agent import RetrievalAgent

    agent = RetrievalAgent()
    state = agent.execute(state)
    state["agent_status"]["retrieval"] = "done"
    state["current_phase"] = "retrieval_done"
    return state


def vision_node(state: MultiAgentState) -> MultiAgentState:
    """Vision agent node."""
    from src.multiagent.agents.vision_agent import VisionAgent

    agent = VisionAgent()
    state = agent.execute(state)
    state["agent_status"]["vision"] = "done"
    state["current_phase"] = "vision_done"
    return state


def content_node(state: MultiAgentState) -> MultiAgentState:
    """Content agent node."""
    from src.multiagent.agents.content_agent import ContentAgent

    agent = ContentAgent()
    state = agent.execute(state)
    state["agent_status"]["content"] = "done"
    state["current_phase"] = "content_done"
    return state


def audio_node(state: MultiAgentState) -> MultiAgentState:
    """Audio agent node."""
    from src.multiagent.agents.audio_agent import AudioAgent

    agent = AudioAgent()
    state = agent.execute(state)
    state["agent_status"]["audio"] = "done"
    state["current_phase"] = "audio_done"
    return state


def route_from_orchestrator(state: MultiAgentState) -> str:
    """Conditional routing function: determines next node after orchestrator."""
    from config.settings import MULTI_AGENT_MAX_ITERATIONS

    phase = state.get("current_phase", "init")
    iteration = state.get("iteration_count", 0)

    # Initial: after intent analysis, start retrieval
    if phase == "intent_analyzed":
        return "retrieval"

    # After retrieval: assess completeness (handled in orchestrator_node)
    if phase == "retrieval_done":
        return "orchestrator"  # Go back to orchestrator for completeness assessment

    # After completeness assessment: decide next step
    if phase == "completeness_assessed":
        if state.get("needs_more_search", False) and iteration < MULTI_AGENT_MAX_ITERATIONS:
            return "retrieval"  # Another search round

        # Materials sufficient, proceed
        modalities = state.get("requested_modalities", ["text"])
        if "image" in modalities and state.get("user_images"):
            return "vision"
        return "content"

    # After vision: go to content
    if phase == "vision_done":
        return "content"

    # After content: check if audio needed
    if phase == "content_done":
        modalities = state.get("requested_modalities", ["text"])
        if "audio" in modalities:
            return "audio"
        return "end"

    # After audio: done
    if phase == "audio_done":
        return "end"

    # After merge: done
    if phase == "completed":
        return "end"

    # Default
    return "end"


def build_multiagent_graph():
    """Build and compile the multi-agent LangGraph StateGraph.

    Returns a compiled graph that can be invoked with a MultiAgentState.
    """
    graph = StateGraph(MultiAgentState)

    # Add nodes
    graph.add_node("orchestrator", orchestrator_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("vision", vision_node)
    graph.add_node("content", content_node)
    graph.add_node("audio", audio_node)

    # Set entry point
    graph.set_entry_point("orchestrator")

    # Conditional edges from orchestrator
    graph.add_conditional_edges(
        "orchestrator",
        route_from_orchestrator,
        {
            "retrieval": "retrieval",
            "vision": "vision",
            "content": "content",
            "audio": "audio",
            "end": END,
        },
    )

    # All worker agents return to orchestrator
    graph.add_edge("retrieval", "orchestrator")
    graph.add_edge("vision", "orchestrator")
    graph.add_edge("content", "orchestrator")
    graph.add_edge("audio", "orchestrator")

    return graph.compile()


def run_multiagent(
    question: str,
    images: list[str] | None = None,
    history: list[dict[str, str]] | None = None,
    session_id: str = "",
) -> dict[str, Any]:
    """Run the multi-agent graph and return the final state.

    This is the main entry point for the multi-agent system.
    """
    import time
    start_time = time.time()

    initial_state = create_initial_state(
        question=question,
        images=images,
        history=history,
        session_id=session_id,
    )

    try:
        graph = build_multiagent_graph()
        final_state = graph.invoke(
            initial_state,
            {"recursion_limit": 50},
        )
    except Exception as e:
        logger.error("Multi-agent execution failed: %s", e)
        # Return partial state with error
        final_state = initial_state
        final_state["error"] = str(e)
        final_state["fallback_used"] = True

    elapsed = time.time() - start_time
    final_state["execution_time"] = elapsed

    logger.info(
        "Multi-agent completed in %.1fs: intent=%s, answer=%d chars, audio=%s",
        elapsed,
        final_state.get("user_intent", "unknown"),
        len(final_state.get("formatted_answer", final_state.get("text_answer", ""))),
        bool(final_state.get("audio_path")),
    )

    return dict(final_state)
