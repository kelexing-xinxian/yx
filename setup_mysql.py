#!/usr/bin/env python3
"""Configure MySQL connection and initialize database yingjianzhushou."""

from __future__ import annotations

import argparse
import getpass
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (  # noqa: E402
    DATA_CHUNKS_DIR,
    MYSQL_DATABASE,
    MYSQL_HOST,
    MYSQL_PORT,
    MYSQL_USER,
    ensure_dirs,
)
from src.storage.mysql_store import MySQLStore  # noqa: E402

ENV_PATH = PROJECT_ROOT / ".env"

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _upsert_env(key: str, value: str) -> None:
    """Update or append a key in .env."""
    lines: list[str] = []
    if ENV_PATH.exists():
        lines = ENV_PATH.read_text(encoding="utf-8").splitlines()

    pattern = re.compile(rf"^{re.escape(key)}=")
    replaced = False
    new_lines: list[str] = []
    for line in lines:
        if pattern.match(line):
            new_lines.append(f"{key}={value}")
            replaced = True
        else:
            new_lines.append(line)

    if not replaced:
        if new_lines and new_lines[-1].strip():
            new_lines.append("")
        new_lines.append(f"{key}={value}")

    ENV_PATH.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def _ensure_mysql_block() -> None:
    """Ensure baseline MySQL keys exist in .env."""
    defaults = {
        "USE_MYSQL": "true",
        "MYSQL_HOST": MYSQL_HOST,
        "MYSQL_PORT": str(MYSQL_PORT),
        "MYSQL_USER": MYSQL_USER,
        "MYSQL_DATABASE": MYSQL_DATABASE,
        "MYSQL_CHARSET": "utf8mb4",
    }
    content = ENV_PATH.read_text(encoding="utf-8") if ENV_PATH.exists() else ""
    for key, value in defaults.items():
        if f"{key}=" not in content:
            _upsert_env(key, value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Setup MySQL for RAG original data storage")
    parser.add_argument("--password", "-p", type=str, help="MySQL password (root or app user)")
    parser.add_argument("--user", type=str, default=MYSQL_USER, help="MySQL username")
    parser.add_argument("--host", type=str, default=MYSQL_HOST)
    parser.add_argument("--port", type=int, default=MYSQL_PORT)
    parser.add_argument("--database", type=str, default=MYSQL_DATABASE)
    parser.add_argument("--sync", action="store_true", help="Sync existing chunks JSON after init")
    parser.add_argument("--write-env", action="store_true", default=True, help="Save credentials to .env")
    args = parser.parse_args()

    password = args.password
    if not password:
        password = getpass.getpass(f"MySQL password for {args.user}@{args.host}: ")

    print(f"正在连接 MySQL {args.user}@{args.host}:{args.port} ...")
    store = MySQLStore(
        host=args.host,
        port=args.port,
        user=args.user,
        password=password,
        database=args.database,
    )

    try:
        store.ensure_schema()
    except Exception as e:
        print(f"❌ 连接失败：{e}")
        print("\n请确认：")
        print("  1. MySQL 服务已启动（服务名 MySQL80）")
        print("  2. 用户名和密码正确")
        print("  3. root 用户允许 localhost 登录")
        print("\n示例：")
        print('  python setup_mysql.py --password "你的密码"')
        sys.exit(1)

    print(f"✅ 数据库 `{args.database}` 表结构已就绪")

    if args.write_env:
        _ensure_mysql_block()
        _upsert_env("USE_MYSQL", "true")
        _upsert_env("MYSQL_HOST", args.host)
        _upsert_env("MYSQL_PORT", str(args.port))
        _upsert_env("MYSQL_USER", args.user)
        _upsert_env("MYSQL_PASSWORD", password)
        _upsert_env("MYSQL_DATABASE", args.database)
        print(f"✅ 已写入 {ENV_PATH}")

    if args.sync:
        ensure_dirs()
        files = sorted(DATA_CHUNKS_DIR.glob("*_chunks.json"))
        if not files:
            print("未找到 chunks JSON，跳过同步。")
            return
        total = 0
        for path in files:
            count = store.sync_from_chunks_json(path)
            total += count
            print(f"  ✅ {path.name} → {count} 片段")
        docs = store.list_documents()
        print(f"\n✅ 同步完成：{len(files)} 个文件，{total} 片段，MySQL 共 {len(docs)} 个文档。")


if __name__ == "__main__":
    main()
