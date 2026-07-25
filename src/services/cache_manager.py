"""Central cache invalidation after ingest / delete."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from src.rag.retriever import RAGRetriever

if TYPE_CHECKING:
    from src.assistant.hardware_assistant import HardwareAssistant

logger = logging.getLogger(__name__)


def invalidate_caches(assistant: HardwareAssistant | None = None) -> None:
    """Clear retrieval and assistant KB caches after knowledge-base changes."""
    RAGRetriever.clear_retrieval_cache()
    if assistant is not None:
        assistant._kb_cache.clear()
    logger.info("Knowledge-base caches invalidated")
