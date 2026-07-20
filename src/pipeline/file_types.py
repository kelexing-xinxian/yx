"""Supported document formats for ingestion."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

# 直接读取文本，跳过 MinerU
DIRECT_TEXT_EXTENSIONS: frozenset[str] = frozenset({".md", ".markdown", ".txt", ".text"})

# 通过 MinerU API 解析（与官方文档一致）
MINERU_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".doc",
        ".docx",
        ".ppt",
        ".pptx",
        ".xls",
        ".xlsx",
        ".png",
        ".jpg",
        ".jpeg",
        ".jp2",
        ".webp",
        ".gif",
        ".bmp",
        ".html",
        ".htm",
    }
)

SUPPORTED_EXTENSIONS: frozenset[str] = DIRECT_TEXT_EXTENSIONS | MINERU_EXTENSIONS


class FileCategory(str, Enum):
    DIRECT_TEXT = "direct_text"
    MINERU = "mineru"
    UNSUPPORTED = "unsupported"


def classify_file(path: str | Path) -> FileCategory:
    """Classify a file by extension."""
    ext = Path(path).suffix.lower()
    if ext in DIRECT_TEXT_EXTENSIONS:
        return FileCategory.DIRECT_TEXT
    if ext in MINERU_EXTENSIONS:
        return FileCategory.MINERU
    return FileCategory.UNSUPPORTED


def validate_file(path: str | Path) -> FileCategory:
    """Validate file extension; raise ValueError if unsupported."""
    src = Path(path)
    category = classify_file(src)
    if category is FileCategory.UNSUPPORTED:
        ext = src.suffix.lower() or "（无扩展名）"
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"不支持的文件格式 {ext}。支持：{supported}")
    return category


def gradio_file_types() -> list[str]:
    """Return file extensions for Gradio File component."""
    return sorted(SUPPORTED_EXTENSIONS)


def format_hint() -> str:
    """Human-readable supported format summary."""
    return (
        "PDF · Word(doc/docx) · PPT(ppt/pptx) · Excel(xls/xlsx) · "
        "图片(png/jpg/jpeg/webp/gif/bmp) · HTML · Markdown · TXT"
    )


def category_label(category: FileCategory) -> str:
    """Short label for progress messages."""
    if category is FileCategory.DIRECT_TEXT:
        return "文本"
    if category is FileCategory.MINERU:
        return "文档"
    return "文件"
