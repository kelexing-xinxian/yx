"""Tests for project diagnostics."""

import json

from src.services.project_doctor import CheckResult, format_markdown, summarize_checks, to_json


def test_summarize_checks_counts_statuses():
    checks = [
        CheckResult("a", "ok", "done"),
        CheckResult("b", "warn", "missing"),
        CheckResult("c", "error", "broken"),
    ]

    assert summarize_checks(checks) == {"ok": 1, "warn": 1, "error": 1}


def test_to_json_contains_summary_and_checks():
    checks = [CheckResult("a", "ok", "done")]

    payload = json.loads(to_json(checks))

    assert payload["summary"]["ok"] == 1
    assert payload["checks"][0]["name"] == "a"


def test_format_markdown_contains_table():
    report = format_markdown([CheckResult("a", "ok", "done", "none")])

    assert "# Project Doctor" in report
    assert "| ok | a | done | none |" in report
