#!/usr/bin/env python3
"""Run lightweight setup diagnostics for the RAG assistant project."""

from __future__ import annotations

import argparse

from src.services.project_doctor import format_markdown, run_checks, to_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Check local project configuration and dependencies.")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = parser.parse_args()

    checks = run_checks()
    print(to_json(checks) if args.json else format_markdown(checks))
    return 1 if any(item.status == "error" for item in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
