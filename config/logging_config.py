"""Structured logging configuration for enterprise observability.

Provides JSON-formatted logs for production and human-readable logs for development.
Supports log levels: DEBUG, INFO, WARNING, ERROR, CRITICAL
"""
from __future__ import annotations

import json
import logging
import logging.handlers
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any


class JsonFormatter(logging.Formatter):
    """JSON log formatter for structured logging."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.utcfromtimestamp(record.created).isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        if hasattr(record, "extra_data"):
            log_entry["data"] = record.extra_data

        if record.exc_info and record.exc_info[0] is not None:
            log_entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_entry, ensure_ascii=False)


class HumanReadableFormatter(logging.Formatter):
    """Human-readable log formatter for development."""

    def format(self, record: logging.LogRecord) -> str:
        level_colors = {
            "DEBUG": "\033[36m",
            "INFO": "\033[32m",
            "WARNING": "\033[33m",
            "ERROR": "\033[31m",
            "CRITICAL": "\033[35m",
        }
        reset = "\033[0m"
        color = level_colors.get(record.levelname, "")

        fmt = f"{color}[%(asctime)s] %(levelname)-8s %(name)s{reset} | %(message)s"
        self._style._fmt = fmt

        log_line = super().format(record)

        if hasattr(record, "extra_data"):
            log_line += f" | {json.dumps(record.extra_data, ensure_ascii=False)}"

        return log_line


def get_log_level() -> str:
    """Get log level from environment."""
    return os.getenv("LOG_LEVEL", "INFO").upper()


def get_log_format() -> str:
    """Get log format from environment."""
    return os.getenv("LOG_FORMAT", "human").lower()


def get_log_dir() -> Path:
    """Get log directory."""
    log_dir = os.getenv("LOG_DIR", "logs")
    path = Path(log_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def setup_logging(
    level: str | None = None,
    log_format: str | None = None,
    log_to_file: bool = True,
) -> None:
    """Configure structured logging.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_format: Output format ('human' or 'json')
        log_to_file: Enable file logging
    """
    level = level or get_log_level()
    log_format = log_format or get_log_format()

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level, logging.INFO))

    root_logger.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level, logging.INFO))

    if log_format == "json":
        console_handler.setFormatter(JsonFormatter())
    else:
        console_handler.setFormatter(HumanReadableFormatter())

    root_logger.addHandler(console_handler)

    if log_to_file:
        try:
            log_dir = get_log_dir()
            log_file = log_dir / f"app_{datetime.now().strftime('%Y%m%d')}.log"

            file_handler = logging.handlers.RotatingFileHandler(
                log_file,
                maxBytes=10 * 1024 * 1024,
                backupCount=5,
                encoding="utf-8",
            )
            file_handler.setLevel(logging.DEBUG)

            if log_format == "json":
                file_handler.setFormatter(JsonFormatter())
            else:
                file_handler.setFormatter(HumanReadableFormatter())

            root_logger.addHandler(file_handler)
        except (OSError, PermissionError) as e:
            root_logger.warning(f"Could not set up file logging: {e}")


def get_logger(name: str) -> logging.Logger:
    """Get a logger with the given name."""
    return logging.getLogger(name)


def log_structured(
    logger: logging.Logger,
    level: int,
    message: str,
    **data: Any,
) -> None:
    """Log a structured message with extra data.

    Usage:
        log_structured(logger, logging.INFO, "Search completed",
                      query="test", results=5, latency_ms=123)
    """
    record = logger.makeRecord(
        logger.name, level, "(extra)", 0, message, (), None,
        extra={"extra_data": data} if data else None,
    )
    if logger.handlers:
        logger.handlers[0].handle(record)