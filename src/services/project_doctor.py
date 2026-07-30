"""Lightweight project diagnostics for local setup and deployment checks."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from config import settings


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str
    detail: str
    hint: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _dependency_check(module_name: str, *, required: bool) -> CheckResult:
    installed = importlib.util.find_spec(module_name) is not None
    if installed:
        return CheckResult(module_name, "ok", "installed")
    status = "error" if required else "warn"
    hint = "Run pip install -r requirements.txt" if required else "Install when enabling this feature"
    return CheckResult(module_name, status, "missing", hint)


def _directory_check(label: str, path: Path) -> CheckResult:
    try:
        path.mkdir(parents=True, exist_ok=True)
        marker = path / ".doctor-write-test"
        marker.write_text("ok", encoding="utf-8")
        marker.unlink(missing_ok=True)
        return CheckResult(label, "ok", str(path))
    except Exception as exc:
        return CheckResult(label, "error", f"{path}: {exc}", "Check filesystem permissions")


def _config_checks() -> list[CheckResult]:
    milvus_mode = "Milvus Lite" if settings.USE_MILVUS_LITE else "Remote Milvus/Zilliz"
    checks = [
        CheckResult("milvus.mode", "ok", milvus_mode),
        CheckResult(
            "deepseek.api_key",
            "ok" if bool(settings.DEEPSEEK_API_KEY) else "warn",
            "configured" if settings.DEEPSEEK_API_KEY else "not configured",
            "Set DEEPSEEK_API_KEY for assistant answers",
        ),
        CheckResult(
            "mineru.token",
            "ok" if bool(settings.MINERU_API_TOKEN) else "warn",
            "configured" if settings.MINERU_API_TOKEN else "not configured",
            "Set MINERU_API_TOKEN for Office/PDF parsing",
        ),
        CheckResult(
            "mysql.mode",
            "ok" if settings.USE_MYSQL else "warn",
            "enabled" if settings.USE_MYSQL else "disabled",
            "Set MYSQL_PASSWORD and USE_MYSQL=true to enable persistence",
        ),
    ]
    return checks


def run_checks() -> list[CheckResult]:
    required_modules = ("gradio", "requests", "dotenv")
    optional_modules = (
        "langchain",
        "langchain_openai",
        "pymilvus",
        "FlagEmbedding",
        "torch",
        "pymysql",
        "duckduckgo_search",
    )
    data_dirs = {
        "data.raw": settings.DATA_RAW_DIR,
        "data.markdown": settings.DATA_MARKDOWN_DIR,
        "data.chunks": settings.DATA_CHUNKS_DIR,
        "data.memory": settings.DATA_MEMORY_DIR,
    }

    checks: list[CheckResult] = []
    checks.extend(_config_checks())
    checks.extend(_directory_check(name, path) for name, path in data_dirs.items())
    checks.extend(_dependency_check(module, required=True) for module in required_modules)
    checks.extend(_dependency_check(module, required=False) for module in optional_modules)
    return checks


def summarize_checks(checks: Iterable[CheckResult]) -> dict[str, int]:
    summary = {"ok": 0, "warn": 0, "error": 0}
    for check in checks:
        summary[check.status] = summary.get(check.status, 0) + 1
    return summary


def to_json(checks: Iterable[CheckResult]) -> str:
    items = list(checks)
    return json.dumps(
        {"summary": summarize_checks(items), "checks": [asdict(item) for item in items]},
        ensure_ascii=False,
        indent=2,
    )


def format_markdown(checks: Iterable[CheckResult]) -> str:
    items = list(checks)
    summary = summarize_checks(items)
    lines = [
        "# Project Doctor",
        "",
        f"Summary: ok={summary.get('ok', 0)}, warn={summary.get('warn', 0)}, error={summary.get('error', 0)}",
        "",
        "| Status | Check | Detail | Hint |",
        "|---|---|---|---|",
    ]
    for item in items:
        lines.append(f"| {item.status} | {item.name} | {item.detail} | {item.hint} |")
    return "\n".join(lines)
