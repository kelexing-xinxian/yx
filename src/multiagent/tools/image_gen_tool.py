"""Image generation tool using ModelScope Z-Image-Turbo or Alibaba Cloud Bailian.

Supports text-to-image and image-to-image generation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import requests

from config.settings import (
    DASHSCOPE_API_KEY,
    IMAGE_OUTPUT_DIR,
    MODELSCOPE_API_TOKEN,
    MODELSCOPE_IMAGE_MODEL,
)

logger = logging.getLogger(__name__)


def generate_image(
    prompt: str,
    reference_image: str | None = None,
    output_path: str | None = None,
    *,
    provider: str = "modelscope",
) -> dict[str, Any]:
    """Generate an image from a text prompt.

    Args:
        prompt: Text description of the image to generate.
        reference_image: Optional reference image path for image-to-image.
        output_path: Output file path (auto-generated if None).
        provider: "modelscope" or "dashscope" (Alibaba Bailian).

    Returns:
        Dict with keys:
        - image_path: str
        - success: bool
        - error: str (if failed)
    """
    prompt = (prompt or "").strip()
    if not prompt:
        return {"success": False, "error": "Empty prompt", "image_path": ""}

    import time
    if not output_path:
        IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = str(IMAGE_OUTPUT_DIR / f"gen_{int(time.time())}.png")

    # Try ModelScope first
    if provider == "modelscope" and MODELSCOPE_API_TOKEN:
        result = _generate_via_modelscope(prompt, reference_image, output_path)
        if result["success"]:
            return result

    # Try Alibaba Cloud Bailian (DashScope)
    if DASHSCOPE_API_KEY and DASHSCOPE_API_KEY != "your_dashscope_key":
        result = _generate_via_dashscope(prompt, reference_image, output_path)
        if result["success"]:
            return result

    # Fallback: download a placeholder image
    return _generate_placeholder(prompt, output_path)


def _generate_via_modelscope(
    prompt: str, reference_image: str | None, output_path: str
) -> dict[str, Any]:
    """Generate image via ModelScope Z-Image-Turbo API."""
    try:
        url = "https://api.modelscope.cn/v1/images/generations"
        headers = {
            "Authorization": f"Bearer {MODELSCOPE_API_TOKEN}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": MODELSCOPE_IMAGE_MODEL,
            "prompt": prompt,
            "n": 1,
            "size": "1024x1024",
            "response_format": "url",
        }

        # Add reference image if provided (image-to-image)
        if reference_image and Path(reference_image).exists():
            import base64
            with open(reference_image, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("utf-8")
            payload["image"] = f"data:image/png;base64,{img_b64}"

        resp = requests.post(url, headers=headers, json=payload, timeout=120)

        if resp.status_code == 200:
            data = resp.json()
            images = data.get("data", data.get("images", []))
            if images and isinstance(images, list):
                img_url = images[0].get("url", images[0].get("b64_json", ""))
                if img_url and img_url.startswith("http"):
                    img_resp = requests.get(img_url, timeout=60)
                    Path(output_path).write_bytes(img_resp.content)
                    logger.info("Image generated via ModelScope: %s", output_path)
                    return {"success": True, "image_path": output_path, "provider": "modelscope"}
                elif img_url:
                    # Base64 encoded image
                    img_data = base64.b64decode(img_url)
                    Path(output_path).write_bytes(img_data)
                    return {"success": True, "image_path": output_path, "provider": "modelscope"}

        logger.warning("ModelScope image gen failed: HTTP %d", resp.status_code)
        try:
            error_data = resp.json()
            error_msg = error_data.get("error", {}).get("message", str(error_data)[:200])
            logger.warning("ModelScope error: %s", error_msg)
        except Exception:
            pass

        return {"success": False, "error": "ModelScope generation failed", "image_path": ""}
    except Exception as e:
        logger.error("ModelScope image generation error: %s", e)
        return {"success": False, "error": str(e), "image_path": ""}


def _generate_via_dashscope(
    prompt: str, reference_image: str | None, output_path: str
) -> dict[str, Any]:
    """Generate image via Alibaba Cloud Bailian (DashScope) API."""
    try:
        url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text2image/image-synthesis"
        headers = {
            "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
            "Content-Type": "application/json",
            "X-DashScope-Async": "enable",
        }
        payload = {
            "model": "wanx-v1",
            "input": {"prompt": prompt},
            "parameters": {"n": 1, "size": "1024*1024"},
        }

        resp = requests.post(url, headers=headers, json=payload, timeout=30)

        if resp.status_code == 200:
            data = resp.json()
            task_id = data.get("output", {}).get("task_id", "")
            if task_id:
                # Poll for result
                import time
                result_url = f"https://dashscope.aliyuncs.com/api/v1/tasks/{task_id}"
                for _ in range(30):
                    time.sleep(2)
                    result_resp = requests.get(
                        result_url,
                        headers={"Authorization": f"Bearer {DASHSCOPE_API_KEY}"},
                        timeout=10,
                    )
                    result_data = result_resp.json()
                    status = result_data.get("output", {}).get("task_status", "")
                    if status == "SUCCEEDED":
                        results = result_data.get("output", {}).get("results", [])
                        if results:
                            img_url = results[0].get("url", "")
                            if img_url:
                                img_resp = requests.get(img_url, timeout=60)
                                Path(output_path).write_bytes(img_resp.content)
                                logger.info("Image generated via DashScope: %s", output_path)
                                return {"success": True, "image_path": output_path, "provider": "dashscope"}
                    elif status == "FAILED":
                        break

        return {"success": False, "error": "DashScope generation failed", "image_path": ""}
    except Exception as e:
        logger.error("DashScope image generation error: %s", e)
        return {"success": False, "error": str(e), "image_path": ""}


def _generate_placeholder(prompt: str, output_path: str) -> dict[str, Any]:
    """Generate a simple placeholder image using PIL when APIs are unavailable."""
    try:
        from PIL import Image, ImageDraw, ImageFont

        img = Image.new("RGB", (1024, 1024), color=(240, 240, 245))
        draw = ImageDraw.Draw(img)

        # Draw text
        try:
            font = ImageFont.truetype("arial.ttf", 30)
        except Exception:
            font = ImageFont.load_default()

        # Wrap text
        lines = []
        words = list(prompt)
        current_line = ""
        for char in words:
            test_line = current_line + char
            if draw.textlength(test_line, font=font) > 900:
                lines.append(current_line)
                current_line = char
            else:
                current_line = test_line
        if current_line:
            lines.append(current_line)

        y = 400
        for line in lines[:10]:
            draw.text((62, y), line, fill=(60, 60, 60), font=font)
            y += 40

        draw.text((62, 950), "[Generated Image Placeholder]", fill=(150, 150, 150), font=font)
        img.save(output_path)

        logger.info("Placeholder image generated: %s", output_path)
        return {
            "success": True,
            "image_path": output_path,
            "provider": "placeholder",
            "note": "API unavailable, generated placeholder",
        }
    except Exception as e:
        logger.error("Placeholder generation failed: %s", e)
        return {"success": False, "error": f"All image generation methods failed: {e}", "image_path": ""}
