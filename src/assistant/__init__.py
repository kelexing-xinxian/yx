"""RAG-powered hardware assistant package.

Keep package imports lightweight so rule-only modules can be tested without
installing the optional LangChain runtime stack.
"""

from __future__ import annotations

from typing import Any

from src.assistant.constants import PARADIGM_LABELS

__all__ = ["HardwareAssistant", "PARADIGM_LABELS"]


def __getattr__(name: str) -> Any:
    if name == "HardwareAssistant":
        from src.assistant.hardware_assistant import HardwareAssistant

        return HardwareAssistant
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
