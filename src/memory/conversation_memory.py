"""Simple conversation memory persisted to JSON."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from config.settings import DATA_MEMORY_DIR

logger = logging.getLogger(__name__)


class ConversationMemory:
    """Lightweight session memory for multi-turn dialogue."""

    def __init__(self, session_id: str, user_id: str = "default") -> None:
        self.session_id = session_id
        self.user_id = user_id
        self._path = DATA_MEMORY_DIR / user_id / f"{session_id}.json"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._messages: list[dict[str, Any]] = self._load()

    def _load(self) -> list[dict[str, Any]]:
        if self._path.exists():
            try:
                data = json.loads(self._path.read_text(encoding="utf-8"))
                return data.get("messages", [])
            except (json.JSONDecodeError, OSError):
                logger.warning("Failed to load memory from %s", self._path)
        return []

    def _save(self) -> None:
        payload = {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "updated_at": datetime.now().isoformat(),
            "messages": self._messages,
        }
        self._path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def add(self, role: str, content: str, metadata: dict[str, Any] | None = None) -> None:
        """Add a message to conversation history."""
        entry: dict[str, Any] = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        }
        if metadata:
            entry["metadata"] = metadata
        self._messages.append(entry)
        self._save()

    def get_recent(self, limit: int = 10) -> list[dict[str, str]]:
        """Get recent messages for LLM context (role + content only)."""
        recent = self._messages[-limit:]
        return [{"role": m["role"], "content": m["content"]} for m in recent]

    def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Simple keyword search in conversation history."""
        query_lower = query.lower()
        matched = [
            m for m in self._messages
            if query_lower in m.get("content", "").lower()
        ]
        return matched[-limit:]

    def summary(self) -> dict[str, Any]:
        """Return memory statistics."""
        user_msgs = sum(1 for m in self._messages if m["role"] == "user")
        assistant_msgs = sum(1 for m in self._messages if m["role"] == "assistant")
        return {
            "session_id": self.session_id,
            "total_messages": len(self._messages),
            "user_messages": user_msgs,
            "assistant_messages": assistant_msgs,
        }

    def clear(self) -> None:
        """Clear all messages."""
        self._messages = []
        self._save()
