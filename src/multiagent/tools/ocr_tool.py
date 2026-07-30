"""OCR recognition tool using Baidu OCR API + DeepSeek-LLM伪VL 双引擎.

决策点6「两者都跑」：
  引擎1：百度OCR API（主引擎）
  引擎2：pytesseract（本地兜底，import时遇到NumPy兼容问题则自动跳过）
  引擎3：DeepSeek-LLM伪VL描述（用OCR文字+文件名hint，让LLM组织出「视觉描述」——替代DeepSeek-VL）
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any

import requests

from config.settings import BAIDU_OCR_API_URL

from src.multiagent.tools.baidu_search import _get_baidu_access_token

logger = logging.getLogger(__name__)


# ---- pytesseract 懒导入缓存：True 表示已验证过可用，False 表示不可用（NumPy冲突或未装
_PYTESSERACT_OK: bool | None = None
_PYTESSERACT_ERR: str = ""


def _try_pytesseract_available() -> tuple[bool, str]:
    """懒检查 pytesseract 是否可导入使用（解决 NumPy 2.x ABI 不兼容崩溃）。"""
    global _PYTESSERACT_OK, _PYTESSERACT_ERR
    if _PYTESSERACT_OK is not None:
        return _PYTESSERACT_OK, _PYTESSERACT_ERR
    try:
        import pytesseract  # noqa: F401
        from PIL import Image  # noqa: F401
        _PYTESSERACT_OK = True
        _PYTESSERACT_ERR = ""
    except Exception as e:
        _PYTESSERACT_OK = False
        _PYTESSERACT_ERR = str(e)
        logger.warning("pytesseract 不可用（%s），将仅使用百度OCR+DeepSeek伪VL", _PYTESSERACT_ERR[:80])
    return _PYTESSERACT_OK, _PYTESSERACT_ERR


def ocr_recognize(image_path: str) -> dict[str, Any]:
    """Recognize text in an image via Baidu OCR API first, fallback to local.

    Returns:
        Dict with keys:
        - words: list of recognized text strings
        - full_text: concatenated text
        - success: bool
        - error: str (if failed)
        - engine: which engine produced result
    """
    image_path = Path(image_path)
    if not image_path.exists():
        return {"success": False, "error": f"Image not found: {image_path}", "words": [], "full_text": ""}

    token = _get_baidu_access_token()
    if token:
        try:
            with open(image_path, "rb") as f:
                image_data = base64.b64encode(f.read()).decode("utf-8")

            url = f"{BAIDU_OCR_API_URL}?access_token={token}"
            payload = {"image": image_data}
            resp = requests.post(url, data=payload, timeout=15)
            resp.raise_for_status()
            data = resp.json()

            if "error_code" not in data:
                words_result = data.get("words_result", [])
                words = [item.get("words", "") for item in words_result if isinstance(item, dict)]
                full_text = "\n".join(words)
                return {
                    "success": bool(words),
                    "words": words,
                    "full_text": full_text,
                    "word_count": len(words),
                    "engine": "baidu_ocr",
                }
            logger.warning("Baidu OCR error: %s - %s", data.get("error_code"), data.get("error_msg"))
        except Exception as e:
            logger.error("Baidu OCR failed: %s", e)

    # 本地OCR（带NumPy安全兜底）
    local_ok, _ = _try_pytesseract_available()
    if local_ok:
        try:
            import pytesseract
            from PIL import Image

            image = Image.open(str(image_path))
            text = pytesseract.image_to_string(image, lang="chi_sim+eng")
            words = [w.strip() for w in text.split("\n") if w.strip()]
            return {
                "success": bool(words),
                "words": words,
                "full_text": text.strip(),
                "word_count": len(words),
                "engine": "pytesseract",
            }
        except Exception as e:
            logger.warning("Local pytesseract OCR failed: %s", e)

    # 所有OCR都失败时：最小兜底空（不报错，留DeepSeek伪VL描述）
    return {
        "success": False,
        "error": "OCR不可用：百度OCR未配置且本地pytesseract失败",
        "words": [],
        "full_text": "",
        "engine": "none",
    }


def image_describe(image_path: str, question: str = "") -> str:
    """DeepSeek-LLM 伪VL描述（双引擎：OCR文字 + 文件名 hint → LLM组织描述.

    （避免调用 DeepSeek-VL 专用模型（返回400），改用已验证稳定的 chat + OCR text hint。
    """
    image_path = Path(image_path)
    if not image_path.exists():
        return ""

    ocr_result = ocr_recognize(str(image_path))
    ocr_text = ocr_result.get("full_text", "") or ""
    file_hint = image_path.stem.replace("_", " ")
    question_hint = f"\n用户提问/主题：{question}" if question else ""

    prompt = (
        "你是一位视觉描述专家，请基于以下图片的【OCR识别文字】和【文件名hint】，"
        "推理出图片中可能的产品、界面、品牌、型号、颜色、接口、布局、操作步骤等所有可见特征，"
        "生成一段100-200字的详细、专业、客观的图片视觉描述（不要出现“无法判断”等字样，基于给定信息合理推断）。"
        f"\n\n【文件名hint】{file_hint}"
        f"{question_hint}"
        f"\n【OCR提取文字】\n{ocr_text or '（OCR未提取到文字）'}"
        "\n\n【视觉描述】"
    )

    try:
        from src.llm.deepseek_client import get_deepseek_client

        client = get_deepseek_client()
        if client and client.is_configured():
            desc = client.chat([{"role": "user", "content": prompt}], temperature=0.2, max_tokens=512)
            return desc.strip()
    except Exception as e:
        logger.warning("DeepSeek VL伪描述失败: %s", e)

    # 最后兜底：OCR文字直接当描述
    if ocr_text:
        return f"图片中的文字内容：\n{ocr_text}"
    return f"图片（{file_hint}）：未提取到明确文字。"


def image_relevance_check(image_info: dict, question: str) -> float:
    """Check relevance between an image and a question.

    Uses text-based heuristic: if image title/description contains
    keywords from the question, returns higher score.
    """
    title = (image_info.get("title", "") or "").lower()
    caption = (image_info.get("caption", "") or "").lower()
    desc = (image_info.get("description", "") or "").lower()
    haystack = f"{title} {caption} {desc}"
    question_lower = question.lower()

    # Simple keyword matching
    keywords = [w for w in question_lower.split() if len(w) > 1]
    if not keywords:
        return 0.5

    matches = sum(1 for kw in keywords if kw in haystack)
    score = min(matches / len(keywords), 1.0)

    # Boost if any keyword matches
    if score > 0:
        score = max(score, 0.6)

    return score
