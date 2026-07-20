"""Simple in-session conversation memory."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from config.settings import DATA_MEMORY_DIR


class ConversationMemory:
    """Store recent chat turns for multi-turn dialogue."""

    def __init__(self, session_id: str, user_id: str = "default") -> None:
        self.session_id = session_id
        self.user_id = user_id
        self._messages: list[dict[str, Any]] = []
        self._dir = DATA_MEMORY_DIR / user_id
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / f"{session_id}.json"
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            self._messages = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:
            self._messages = []

    def _save(self) -> None:
        self._path.write_text(
            json.dumps(self._messages, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def add(self, role: str, content: str, metadata: dict[str, Any] | None = None) -> None:
        entry: dict[str, Any] = {
            "role": role,
            "content": content,
            "time": datetime.now().isoformat(timespec="seconds"),
        }
        if metadata:
            entry["metadata"] = metadata
        self._messages.append(entry)
        self._save()

    def get_recent(self, limit: int = 6) -> list[dict[str, str]]:
        recent = self._messages[-limit:]
        return [{"role": m["role"], "content": m["content"]} for m in recent if m["role"] in ("user", "assistant")]

    def clear(self) -> None:
        self._messages = []
        if self._path.exists():
            self._path.unlink()

    def summary(self) -> dict[str, Any]:
        return {
            "消息数": len(self._messages),
            "用户消息": sum(1 for m in self._messages if m["role"] == "user"),
        }

    def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        hits = [m for m in self._messages if query.lower() in m.get("content", "").lower()]
        return hits[-limit:]
