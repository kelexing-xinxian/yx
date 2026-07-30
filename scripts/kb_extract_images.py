"""阶段A · MinerU解析结果中图片抽取 + KB图片元数据入库。

决策点3「允许重跑解析」：支持对 data/markdown 下所有 MinerU markdown 文件重新扫描，
抽取其中的 `![caption](images/xxx.png)` 图片引用，生成 KBImageRecord 写入
KB_IMAGES_METADATA_FILE（jsonl格式，KBImageIndex 用），同时把 MinerU images 文件夹
中的图片拷贝到 KB_IMAGES_DIR 统一管理。

决策点1「采纳全部」：MinerU markdown 的标题层级 `# / ## / ###` 作为 heading_path，
用于向量化文本和后续章节锚点。
"""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config.settings import (
    DATA_MARKDOWN_DIR,
    KB_IMAGES_COLLECTION,
    KB_IMAGES_DIR,
    KB_IMAGES_METADATA_FILE,
    ensure_dirs,
)
from src.vector_store.kb_image_index import KBImageIndex, KBImageRecord

logger = logging.getLogger(__name__)

# 匹配 Markdown 图片：![alt](path "optional title")
MD_IMG_PATTERN = re.compile(r"!\[([^\]]*)\]\(\s*([^\s\)]+)\s*(?:\"([^\"]*)\")?\s*\)")

# MinerU 标题行
HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class ParsedImage:
    doc_id: str
    doc_title: str
    heading_path: str
    caption: str
    rel_image_path: str  # markdown中写的原始路径（相对或绝对）
    resolved_image_path: str  # 解析后确定存在的本地绝对路径
    keywords: list[str]
    page: int = -1
    seq: int = 0


def _resolve_image_path(md_file: Path, md_rel_path: str) -> Path | None:
    """解析markdown文件中的图片相对路径为绝对路径。"""
    # MinerU结构：md_file.parent/images/xxx.png（常见）
    candidates: list[Path] = []
    if re.match(r"^[a-zA-Z]:[\\/]", md_rel_path) or md_rel_path.startswith("/"):
        candidates.append(Path(md_rel_path))
    else:
        candidates.append(md_file.parent / md_rel_path)
        # MinerU convention: <docname>.md 同目录下 images/
        candidates.append(md_file.parent / "images" / Path(md_rel_path).name)
        # 全局 images/ 目录
        candidates.append(DATA_MARKDOWN_DIR / "images" / Path(md_rel_path).name)
    for c in candidates:
        if c.exists() and c.is_file():
            return c.resolve()
    return None


def _extract_keywords(doc_title: str, heading_path: str, caption: str) -> list[str]:
    text = f"{doc_title} {heading_path} {caption}"
    terms = re.findall(r"[\u4e00-\u9fa5A-Za-z0-9\-]{2,15}", text)
    seen: set[str] = set()
    out: list[str] = []
    for t in terms:
        if t in seen:
            continue
        seen.add(t)
        out.append(t)
        if len(out) >= 12:
            break
    return out


def scan_markdown_file(md_file: Path) -> list[ParsedImage]:
    """扫描单个 MinerU markdown 文件，抽取所有图片引用。"""
    try:
        text = md_file.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        logger.warning("读取失败 %s: %s", md_file, e)
        return []

    doc_title = md_file.stem
    lines = text.splitlines()
    heading_stack: list[str] = []  # 当前标题栈（用于维护 heading_path
    seq = 0
    parsed: list[ParsedImage] = []

    for line in lines:
        m_head = HEADING_PATTERN.match(line.rstrip())
        if m_head:
            level = len(m_head.group(1))
            title = m_head.group(2).strip()
            # pop 同级或更深的标题
            while len(heading_stack) >= level:
                heading_stack.pop()
            heading_stack.append(title)
            # 继续下一行（标题行本身不含图片）
            continue

        # 在行内查找所有图片
        for m in MD_IMG_PATTERN.finditer(line):
            caption = (m.group(1) or m.group(3) or "").strip()
            rel = (m.group(2) or "").strip()
            if not rel:
                continue
            resolved = _resolve_image_path(md_file, rel)
            if resolved is None:
                continue
            seq += 1
            heading_path = " > ".join(heading_stack) if heading_stack else doc_title
            keywords = _extract_keywords(doc_title, heading_path, caption)
            # doc_id = md_file 的稳定哈希（短）
            doc_id = hashlib.sha1(str(md_file.resolve()).encode("utf-8")).hexdigest()[:12]
            parsed.append(ParsedImage(
                doc_id=doc_id,
                doc_title=doc_title,
                heading_path=heading_path[:256],
                caption=caption[:512],
                rel_image_path=rel,
                resolved_image_path=str(resolved),
                keywords=keywords,
                page=-1,  # 从文件名匹配 page-xxx.png 可推断
                seq=seq,
            ))
    return parsed


def extract_all_doc_images(
    *,
    force_rebuild: bool = False,
    copy_to_kb_dir: bool = True,
) -> tuple[int, int]:
    """阶段A1：扫描所有markdown，抽取图片写入KB_IMAGES_METADATA_FILE（可重跑。

    Args:
        force_rebuild: True 则清空 metadata 文件重建；False 仅追加新doc（按doc_id去重）
        copy_to_kb_dir: 是否把图片统一复制到 KB_IMAGES_DIR 管理
    Returns:
        (num_docs_scanned, num_images_written)
    """
    ensure_dirs()
    md_files = sorted(DATA_MARKDOWN_DIR.glob("**/*.md"))
    if not md_files:
        logger.warning("DATA_MARKDOWN_DIR=%s 下没有任何markdown文件", DATA_MARKDOWN_DIR)
        return 0, 0

    # 读取已有 metadata，按 doc_id 去重（防止同一文档重复抽取）
    existing_doc_ids: set[str] = set()
    existing_image_ids: set[str] = set()
    if not force_rebuild and KB_IMAGES_METADATA_FILE.exists():
        try:
            with open(KB_IMAGES_METADATA_FILE, "r", encoding="utf-8") as f:
                import json as _json
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = _json.loads(line)
                        if obj.get("doc_id"):
                            existing_doc_ids.add(obj["doc_id"])
                        if obj.get("image_id"):
                            existing_image_ids.add(obj["image_id"])
                    except Exception:
                        continue
        except Exception as e:
            logger.warning("读取旧metadata失败，忽略: %s", e)

    if force_rebuild:
        KB_IMAGES_METADATA_FILE.unlink(missing_ok=True)
        existing_doc_ids.clear()
        existing_image_ids.clear()

    all_records: list[KBImageRecord] = []
    docs_touched = 0

    for md_file in md_files:
        doc_id = hashlib.sha1(str(md_file.resolve()).encode("utf-8")).hexdigest()[:12]
        if not force_rebuild and doc_id in existing_doc_ids:
            continue  # 已扫描过的文档跳过
        docs_touched += 1

        parsed_images = scan_markdown_file(md_file)
        if not parsed_images:
            continue

        for p in parsed_images:
            image_id = f"{p.doc_id}_{p.seq:04d}"
            if image_id in existing_image_ids:
                continue

            # 拷贝到 KB_IMAGES_DIR（统一管理）
            final_image_path = p.resolved_image_path
            if copy_to_kb_dir:
                KB_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
                suffix = Path(p.resolved_image_path).suffix.lower() or ".png"
                target = KB_IMAGES_DIR / f"{image_id}{suffix}"
                if not target.exists():
                    try:
                        shutil.copy2(p.resolved_image_path, target)
                        final_image_path = str(target.resolve())
                    except Exception as e:
                        logger.warning("拷贝图片失败，保留原路径: %s", e)
                        final_image_path = p.resolved_image_path
                else:
                    final_image_path = str(target.resolve())

            all_records.append(KBImageRecord(
                image_id=image_id,
                doc_id=p.doc_id,
                page=p.page,
                seq=p.seq,
                image_path=final_image_path,
                caption=p.caption,
                heading_path=p.heading_path,
                keywords=p.keywords,
                doc_title=p.doc_title,
            ))

    if all_records:
        idx = KBImageIndex()
        idx.append_records(all_records)
        logger.info("文档图片抽取完成：扫描文档%d，新增图片元数据%d", docs_touched, len(all_records))

    return docs_touched, len(all_records)


def extract_and_build_index(
    *,
    force_rebuild: bool = False,
    build_milvus_index: bool = True,
) -> dict[str, Any]:
    """一站式入口：抽取图片 → 写 metadata.jsonl → 可选构建Milvus向量索引。

    决策点3「允许重跑解析」：force_rebuild=True 可全量重跑。
    """
    ensure_dirs()
    docs_scanned, imgs_written = extract_all_doc_images(force_rebuild=force_rebuild)
    milvus_result = (0, 0)
    if build_milvus_index:
        try:
            idx = KBImageIndex()
            milvus_result = idx.build_index(force_rebuild=force_rebuild)
        except Exception as e:
            logger.warning("KB图片索引构建失败: %s", e)
    return {
        "docs_scanned": docs_scanned,
        "images_written": imgs_written,
        "metadata_file": str(KB_IMAGES_METADATA_FILE),
        "kb_images_dir": str(KB_IMAGES_DIR),
        "milvus_collection": KB_IMAGES_COLLECTION,
        "milvus_metadata_total": milvus_result[0],
        "milvus_inserted": milvus_result[1],
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="阶段A：知识库图片抽取+向量索引（可重跑）")
    parser.add_argument("--force", action="store_true", help="强制重跑：清空metadata+Milvus重建")
    parser.add_argument("--no-index", action="store_true", help="只抽取图片，不构建Milvus索引")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
    res = extract_and_build_index(force_rebuild=args.force, build_milvus_index=not args.no_index)
    print("\n=== 阶段A执行结果 ===")
    for k, v in res.items():
        print(f"  {k}: {v}")
