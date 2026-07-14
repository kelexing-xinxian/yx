#!/usr/bin/env python3
"""CLI chat interface for T2 Hardware Assistant."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import ensure_dirs  # noqa: E402

ensure_dirs()

from src.assistant.hardware_assistant import HardwareAssistant  # noqa: E402


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="T2 Hardware Assistant CLI")
    parser.add_argument("--question", "-q", type=str, help="Single question mode")
    parser.add_argument("--top-k", type=int, default=5, help="Number of retrieved chunks")
    args = parser.parse_args()

    print("正在初始化讯飞星火 T2 硬件助手...")
    assistant = HardwareAssistant()
    stats = assistant.get_stats()
    print(f"知识库条目：{stats['知识库条目']} | 文档：{stats['当前文档']}")
    print("-" * 50)

    if args.question:
        result = assistant.ask(args.question, top_k=args.top_k)
        print(f"\n问：{result['question']}\n")
        print(f"答：{result['answer']}\n")
        if result["sources"]:
            print("参考章节：")
            for s in result["sources"]:
                print(f"  [{s['score']:.3f}] {s['heading']}")
        return

    print("进入交互模式，输入 quit 退出。\n")
    while True:
        try:
            question = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("再见！")
            break

        result = assistant.ask(question, top_k=args.top_k)
        print(f"\n助手：{result['answer']}\n")


if __name__ == "__main__":
    main()
