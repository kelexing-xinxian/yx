"""Video generation tool using Alibaba Cloud Bailian (Tongyi Wanxiang).

Supports text-to-video and image-to-video generation via DashScope async API.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import requests

from config.settings import (
    DASHSCOPE_API_KEY,
    DASHSCOPE_VIDEO_DURATION,
    DASHSCOPE_VIDEO_MODEL,
    DASHSCOPE_VIDEO_POLL_INTERVAL,
    DASHSCOPE_VIDEO_POLL_MAX,
    DASHSCOPE_VIDEO_RESOLUTION,
    VIDEO_OUTPUT_DIR,
)

logger = logging.getLogger(__name__)


def generate_video(
    prompt: str,
    reference_image: str | None = None,
    output_path: str | None = None,
) -> dict[str, Any]:
    """Generate a short video from a text prompt.

    Args:
        prompt: Text description of the video to generate.
        reference_image: Optional first-frame image path for image-to-video.
        output_path: Output file path (auto-generated if None).

    Returns:
        Dict with keys:
        - video_path: str
        - success: bool
        - error: str (if failed)
    """
    prompt = (prompt or "").strip()
    if not prompt:
        return {"success": False, "error": "Empty prompt", "video_path": ""}

    if not output_path:
        VIDEO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = str(VIDEO_OUTPUT_DIR / f"gen_{int(time.time())}.mp4")

    # Bailian / DashScope
    if DASHSCOPE_API_KEY and DASHSCOPE_API_KEY != "your_dashscope_key":
        result = _generate_via_dashscope(prompt, reference_image, output_path)
        if result["success"]:
            return result

    # Fallback: generate a placeholder video file
    return _generate_placeholder_video(prompt, output_path)


def _generate_via_dashscope(
    prompt: str, reference_image: str | None, output_path: str
) -> dict[str, Any]:
    """Generate video via DashScope Tongyi Wanxiang async API."""
    try:
        url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/video-generation/video-synthesis"
        headers = {
            "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
            "Content-Type": "application/json",
            "X-DashScope-Async": "enable",
        }

        media: list[dict[str, Any]] = []
        if reference_image and Path(reference_image).exists():
            import base64
            with open(reference_image, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("utf-8")
            media.append({
                "type": "first_frame",
                "url": f"data:image/png;base64,{img_b64}",
            })

        payload: dict[str, Any] = {
            "model": DASHSCOPE_VIDEO_MODEL,
            "input": {
                "prompt": prompt,
            },
            "parameters": {
                "resolution": DASHSCOPE_VIDEO_RESOLUTION,
                "duration": DASHSCOPE_VIDEO_DURATION,
                "prompt_extend": True,
                "watermark": False,
            },
        }
        if media:
            payload["input"]["media"] = media

        resp = requests.post(url, headers=headers, json=payload, timeout=60)

        if resp.status_code != 200:
            logger.warning("DashScope video submit failed: HTTP %d", resp.status_code)
            try:
                logger.warning("DashScope error: %s", resp.text[:300])
            except Exception:
                pass
            return {"success": False, "error": f"Submit failed: HTTP {resp.status_code}", "video_path": ""}

        data = resp.json()
        task_id = data.get("output", {}).get("task_id", "")
        if not task_id:
            logger.warning("DashScope video submit returned no task_id: %s", data)
            return {"success": False, "error": "No task_id returned", "video_path": ""}

        # Poll for result
        result_url = f"https://dashscope.aliyuncs.com/api/v1/tasks/{task_id}"
        for i in range(DASHSCOPE_VIDEO_POLL_MAX):
            time.sleep(DASHSCOPE_VIDEO_POLL_INTERVAL)
            result_resp = requests.get(
                result_url,
                headers={"Authorization": f"Bearer {DASHSCOPE_API_KEY}"},
                timeout=30,
            )
            if result_resp.status_code != 200:
                continue

            result_data = result_resp.json()
            status = result_data.get("output", {}).get("task_status", "")
            logger.info("DashScope video task %s status: %s", task_id, status)

            if status == "SUCCEEDED":
                results = result_data.get("output", {}).get("results", [])
                if results:
                    video_url = results[0].get("url", "")
                    if video_url:
                        video_resp = requests.get(video_url, timeout=120)
                        Path(output_path).write_bytes(video_resp.content)
                        logger.info("Video generated via DashScope: %s", output_path)
                        return {"success": True, "video_path": output_path, "provider": "dashscope"}
                return {"success": False, "error": "No video URL in succeeded task", "video_path": ""}

            if status in ("FAILED", "CANCELLED"):
                error_msg = result_data.get("output", {}).get("message", "Unknown error")
                logger.warning("DashScope video task failed: %s", error_msg)
                return {"success": False, "error": f"Task {status}: {error_msg}", "video_path": ""}

        return {"success": False, "error": "Video generation timeout", "video_path": ""}

    except Exception as e:
        logger.error("DashScope video generation error: %s", e)
        return {"success": False, "error": str(e), "video_path": ""}


def _generate_placeholder_video(prompt: str, output_path: str) -> dict[str, Any]:
    """Generate a simple placeholder video when APIs are unavailable.

    Creates an animated GIF-like MP4 using available libraries. Falls back to
    a static image with a note if no video library is available.
    """
    try:
        # Try OpenCV first
        import cv2
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont

        width, height = 720, 480
        fps = 10
        duration = 3  # seconds
        total_frames = fps * duration

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        try:
            font = ImageFont.truetype("arial.ttf", 28)
        except Exception:
            font = ImageFont.load_default()

        for frame_idx in range(total_frames):
            # Gradient background
            img = Image.new("RGB", (width, height), color=(240, 248, 255))
            draw = ImageDraw.Draw(img)

            # Animated progress bar
            bar_width = int((width - 120) * (frame_idx / total_frames))
            draw.rounded_rectangle(
                [60, height // 2 + 40, width - 60, height // 2 + 70],
                radius=8,
                outline=(200, 210, 220),
                width=2,
            )
            draw.rounded_rectangle(
                [60, height // 2 + 40, 60 + bar_width, height // 2 + 70],
                radius=8,
                fill=(13, 148, 136),
            )

            # Title
            draw.text((60, 80), "AI 视频生成占位", fill=(13, 148, 136), font=font)

            # Wrap prompt text
            lines = []
            current_line = ""
            for char in prompt:
                test_line = current_line + char
                if draw.textlength(test_line, font=font) > width - 120:
                    lines.append(current_line)
                    current_line = char
                else:
                    current_line = test_line
            if current_line:
                lines.append(current_line)

            y = 140
            for line in lines[:8]:
                draw.text((60, y), line, fill=(60, 60, 60), font=font)
                y += 36

            draw.text(
                (60, height - 60),
                "[API 未配置或调用失败，此为占位视频]",
                fill=(150, 150, 150),
                font=font,
            )

            frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            writer.write(frame)

        writer.release()
        logger.info("Placeholder video generated: %s", output_path)
        return {
            "success": True,
            "video_path": output_path,
            "provider": "placeholder",
            "note": "API unavailable, generated placeholder video",
        }

    except Exception as e:
        logger.warning("Placeholder video generation failed: %s", e)

    # Final fallback: return an image as a static placeholder
    try:
        from PIL import Image, ImageDraw, ImageFont

        img = Image.new("RGB", (720, 480), color=(240, 248, 255))
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("arial.ttf", 24)
        except Exception:
            font = ImageFont.load_default()

        draw.text((60, 80), "AI 视频生成占位", fill=(13, 148, 136), font=font)
        y = 140
        for line in _wrap_text(prompt, draw, font, 600)[:8]:
            draw.text((60, y), line, fill=(60, 60, 60), font=font)
            y += 32
        draw.text(
            (60, 400),
            "[API 未配置或调用失败，无法生成视频]",
            fill=(150, 150, 150),
            font=font,
        )

        # Save as mp4 isn't possible with PIL, save as png instead
        placeholder_path = output_path.replace(".mp4", ".png")
        img.save(placeholder_path)
        return {
            "success": True,
            "video_path": placeholder_path,
            "provider": "placeholder_image",
            "note": "API unavailable, generated placeholder image",
        }
    except Exception as e2:
        logger.error("All placeholder generation failed: %s", e2)
        return {"success": False, "error": f"Video generation failed: {e2}", "video_path": ""}


def _wrap_text(text: str, draw: Any, font: Any, max_width: int) -> list[str]:
    """Wrap text to fit within max_width."""
    lines = []
    current_line = ""
    for char in text:
        test_line = current_line + char
        if draw.textlength(test_line, font=font) > max_width:
            lines.append(current_line)
            current_line = char
        else:
            current_line = test_line
    if current_line:
        lines.append(current_line)
    return lines
