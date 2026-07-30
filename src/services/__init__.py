"""Services module - Business logic layer.

Provides service classes that separate business logic from UI.
"""
from __future__ import annotations

from typing import Any

__all__ = [
    "ChatService",
    "DocumentService",
    "SearchService",
    "HealthService",
    "invalidate_caches",
]


def __getattr__(name: str) -> Any:
    if name == "ChatService":
        from src.services.chat_service import ChatService
        return ChatService
    if name == "DocumentService":
        from src.services.document_service import DocumentService
        return DocumentService
    if name == "SearchService":
        from src.services.search_service import SearchService
        return SearchService
    if name == "HealthService":
        from src.services.health_service import HealthService
        return HealthService
    if name == "invalidate_caches":
        from src.services.cache_manager import invalidate_caches
        return invalidate_caches
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")