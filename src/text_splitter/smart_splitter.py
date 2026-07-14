"""Smart markdown chunking with heading awareness and recursive splitting."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import CHUNK_OVERLAP, CHUNK_SIZE, MIN_CHUNK_LENGTH

logger = logging.getLogger(__name__)

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
IMAGE_ONLY_PATTERN = re.compile(r"^!\[.*\]\(.*\)\s*$")


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "content": self.content,
            "metadata": self.metadata,
        }


class SmartSplitter:
    """Markdown-aware splitter: heading groups + recursive sub-splitting."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        min_chunk_length: int | None = None,
        max_heading_level: int = 3,
    ) -> None:
        self.chunk_size = chunk_size or CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or CHUNK_OVERLAP
        self.min_chunk_length = min_chunk_length or MIN_CHUNK_LENGTH
        self.max_heading_level = max_heading_level
        self._recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", "；", ".", " ", ""],
        )

    def _is_noise(self, text: str) -> bool:
        stripped = text.strip()
        if not stripped:
            return True
        if len(stripped) < self.min_chunk_length:
            return True
        if IMAGE_ONLY_PATTERN.match(stripped):
            return True
        return False

    def _parse_sections(self, markdown: str) -> list[dict[str, Any]]:
        """Split markdown into sections by headings up to max_heading_level."""
        lines = markdown.splitlines()
        sections: list[dict[str, Any]] = []
        heading_stack: list[tuple[int, str]] = []
        current_lines: list[str] = []
        current_heading = ""
        current_path = ""

        def flush() -> None:
            if current_lines:
                content = "\n".join(current_lines).strip()
                if content:
                    sections.append(
                        {
                            "content": content,
                            "heading": current_heading,
                            "heading_path": current_path,
                        }
                    )

        for line in lines:
            match = HEADING_PATTERN.match(line)
            if match:
                level = len(match.group(1))
                if level <= self.max_heading_level:
                    flush()
                    current_lines = []
                    title = match.group(2).strip()
                    heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
                    heading_stack.append((level, title))
                    current_heading = title
                    current_path = " > ".join(t for _, t in heading_stack)
                    continue
            current_lines.append(line)

        flush()

        if not sections and markdown.strip():
            sections.append({"content": markdown.strip(), "heading": "", "heading_path": ""})

        return sections

    def _sub_split(self, content: str) -> list[str]:
        if len(content) <= self.chunk_size:
            return [content]
        return self._recursive_splitter.split_text(content)

    def split_markdown(
        self,
        markdown: str,
        document_id: str,
        source: str,
    ) -> list[Chunk]:
        """Split markdown text into chunks with metadata."""
        sections = self._parse_sections(markdown)
        chunks: list[Chunk] = []
        chunk_index = 0

        for section in sections:
            sub_texts = self._sub_split(section["content"])
            for sub_text in sub_texts:
                if self._is_noise(sub_text):
                    continue
                chunk_id = f"{document_id}_{chunk_index:04d}"
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        content=sub_text.strip(),
                        metadata={
                            "source": source,
                            "heading": section["heading"],
                            "heading_path": section["heading_path"],
                            "chunk_index": chunk_index,
                        },
                    )
                )
                chunk_index += 1

        logger.info("Split document %s into %d chunks", document_id, len(chunks))
        return chunks

    def split_file(
        self,
        md_path: Path,
        document_id: str | None = None,
        source: str | None = None,
    ) -> list[Chunk]:
        """Read markdown file and split into chunks."""
        text = md_path.read_text(encoding="utf-8")
        doc_id = document_id or md_path.stem
        src = source or md_path.name
        return self.split_markdown(text, doc_id, src)

    def save_chunks(self, chunks: list[Chunk], output_path: Path) -> None:
        """Save chunks to JSON file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        data = [c.to_dict() for c in chunks]
        output_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Saved %d chunks to %s", len(chunks), output_path)
