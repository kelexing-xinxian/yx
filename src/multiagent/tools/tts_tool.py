"""TTS voice synthesis tool using ModelScope Qwen3-TTS.

Generates professional voice narration with a magnetic female anchor voice.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import requests

from config.settings import (
    AUDIO_OUTPUT_DIR,
    MODELSCOPE_API_TOKEN,
    MODELSCOPE_TTS_MODEL,
)

logger = logging.getLogger(__name__)

# Default voice configuration: magnetic female news anchor
DEFAULT_VOICE_CONFIG: dict[str, Any] = {
    "voice": "磁性女性播音员",
    "description": "一位声音沉稳、富有磁性的女性播音员，语速适中，吐字清晰",
    "speed": 1.0,
    "pitch": 0,
    "volume": 1.0,
    "pause_between_sentences": 0.3,
}


def qwen_tts_synthesize(
    text: str,
    voice_config: dict[str, Any] | None = None,
    output_path: str | None = None,
) -> dict[str, Any]:
    """Synthesize speech from text via ModelScope Qwen3-TTS API.

    Args:
        text: Text to convert to speech.
        voice_config: Voice configuration dict (optional).
        output_path: Output file path (auto-generated if None).

    Returns:
        Dict with keys:
        - audio_path: str (path to audio file)
        - success: bool
        - duration: float (estimated duration in seconds)
        - error: str (if failed)
    """
    text = (text or "").strip()
    if not text:
        return {"success": False, "error": "Empty text", "audio_path": "", "duration": 0.0}

    config = {**DEFAULT_VOICE_CONFIG, **(voice_config or {})}

    if not MODELSCOPE_API_TOKEN:
        logger.warning("ModelScope API token not configured for TTS")
        return _tts_fallback(text, output_path)

    # Generate output path
    if not output_path:
        AUDIO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        import time
        output_path = str(AUDIO_OUTPUT_DIR / f"tts_{int(time.time())}.wav")

    try:
        url = "https://api.modelscope.cn/v1/audio/speech"
        headers = {
            "Authorization": f"Bearer {MODELSCOPE_API_TOKEN}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": MODELSCOPE_TTS_MODEL,
            "input": text,
            "voice": config.get("voice", DEFAULT_VOICE_CONFIG["voice"]),
            "voice_description": config.get("description", DEFAULT_VOICE_CONFIG["description"]),
            "speed": config.get("speed", 1.0),
            "response_format": "wav",
        }

        resp = requests.post(url, headers=headers, json=payload, timeout=120)

        if resp.status_code == 200:
            # Response is audio binary data
            content_type = resp.headers.get("Content-Type", "")
            if "audio" in content_type or len(resp.content) > 1000:
                Path(output_path).write_bytes(resp.content)
                # Estimate duration: ~150 words per minute for Chinese
                char_count = len(text)
                duration = char_count / 4.0  # rough estimate
                logger.info("TTS synthesized: %s (%.1fs est)", output_path, duration)
                return {
                    "success": True,
                    "audio_path": output_path,
                    "duration": duration,
                }
            # If JSON response with URL
            try:
                data = resp.json()
                audio_url = data.get("audio_url", data.get("url", data.get("data", "")))
                if audio_url and isinstance(audio_url, str) and audio_url.startswith("http"):
                    audio_resp = requests.get(audio_url, timeout=60)
                    Path(output_path).write_bytes(audio_resp.content)
                    return {
                        "success": True,
                        "audio_path": output_path,
                        "duration": len(text) / 4.0,
                    }
            except Exception:
                pass

        # Check for JSON error response
        try:
            error_data = resp.json()
            error_msg = error_data.get("error", {}).get("message", str(error_data))
        except Exception:
            error_msg = f"HTTP {resp.status_code}"

        logger.warning("TTS API error: %s, falling back", error_msg)
        return _tts_fallback(text, output_path)

    except Exception as e:
        logger.error("TTS synthesis failed: %s", e)
        return _tts_fallback(text, output_path)


def _tts_fallback(text: str, output_path: str | None) -> dict[str, Any]:
    """Fallback: try edge-tts (Microsoft Edge TTS, free, no API key needed)."""
    try:
        import asyncio
        import edge_tts

        # Resolve output path before entering async context
        resolved_path = output_path
        if not resolved_path:
            AUDIO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            import time
            resolved_path = str(AUDIO_OUTPUT_DIR / f"tts_{int(time.time())}.mp3")

        async def _generate():
            communicate = edge_tts.Communicate(text, voice="zh-CN-XiaoxiaoNeural")
            await communicate.save(resolved_path)
            return resolved_path

        loop = asyncio.new_event_loop()
        result_path = loop.run_until_complete(_generate())
        loop.close()

        duration = len(text) / 4.0
        return {
            "success": True,
            "audio_path": result_path,
            "duration": duration,
            "engine": "edge-tts",
        }
    except ImportError:
        logger.warning("edge-tts not installed, TTS unavailable")
        return {
            "success": False,
            "error": "TTS not available: neither ModelScope nor edge-tts is configured",
            "audio_path": "",
            "duration": 0.0,
        }
    except Exception as e:
        logger.error("TTS fallback failed: %s", e)
        return {
            "success": False,
            "error": f"TTS failed: {e}",
            "audio_path": "",
            "duration": 0.0,
        }


def audio_merge(audio_paths: list[str], output_path: str) -> str:
    """Merge multiple audio files into one."""
    try:
        from pydub import AudioSegment

        combined = AudioSegment.empty()
        for path in audio_paths:
            audio = AudioSegment.from_file(path)
            combined += audio
            # Add pause between segments
            combined += AudioSegment.silent(duration=300)

        combined.export(output_path, format="wav")
        return output_path
    except Exception as e:
        logger.error("Audio merge failed: %s", e)
        return audio_paths[0] if audio_paths else ""
