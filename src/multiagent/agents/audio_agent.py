"""Audio Agent — 方案F：磁性女声TTS预设切换 + 音轨合成 mix_audio_to_video.

F1: 预设切换（决策点5「允许切换预设」）
  - state.tts_preset_id 决定使用哪套预设（TTS_VOICE_PRESETS）
  - 磁性女声播音腔默认：female_magnetic_anchor
F2: 如果 state.generated_videos 非空，把TTS音频作为音轨合成到第一个视频里（moviepy）
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any

from config.settings import (
    AUDIO_OUTPUT_DIR,
    MULTI_AGENT_ENABLE_TTS,
    TTS_DEFAULT_PRESET,
    TTS_VOICE_PRESETS,
    ensure_dirs,
)

from src.multiagent.state import MultiAgentState
from src.multiagent.tools.tts_tool import qwen_tts_synthesize, audio_merge

logger = logging.getLogger(__name__)


class AudioAgent:
    """Audio expert: TTS synthesis, voice design, subtitle alignment."""

    def execute(self, state: MultiAgentState) -> MultiAgentState:
        """Synthesize speech from the text answer (with preset support) + optional video mix-in."""
        if not MULTI_AGENT_ENABLE_TTS:
            logger.info("TTS disabled, skipping audio agent")
            state["agent_status"] = state.get("agent_status") or {}
            state["agent_status"]["audio"] = "skipped"
            return state

        state["agent_status"] = state.get("agent_status") or {}

        text_answer = state.get("formatted_answer", "") or state.get("text_answer", "")
        if not text_answer.strip():
            logger.warning("No text to synthesize")
            state["agent_status"]["audio"] = "skipped"
            return state

        # F1: 解析预设（决策点5：允许切换预设）
        preset_id = state.get("tts_preset_id") or TTS_DEFAULT_PRESET
        if preset_id not in TTS_VOICE_PRESETS:
            logger.warning("未知TTS预设 %s，回退到 %s", preset_id, TTS_DEFAULT_PRESET)
            preset_id = TTS_DEFAULT_PRESET
        preset_cfg = TTS_VOICE_PRESETS.get(preset_id, {}) or {}
        # 传给 qwen_tts_synthesize 的参数
        tts_kwargs: dict[str, Any] = {
            "voice": preset_cfg.get("voice"),
            "description": preset_cfg.get("description"),
            "speed": preset_cfg.get("speed"),
            "pitch": preset_cfg.get("pitch"),
            "volume": preset_cfg.get("volume"),
            "zhcn_fallback_voice": preset_cfg.get("zhcn_voice_fallback"),
            "preset_id": preset_id,
        }

        clean_text = self._clean_text_for_tts(text_answer)
        if not clean_text.strip():
            logger.warning("No text after cleaning for TTS")
            state["agent_status"]["audio"] = "skipped"
            return state

        segments = self._split_text(clean_text, max_chars=220)

        if len(segments) <= 1:
            result = qwen_tts_synthesize(clean_text, **tts_kwargs)
            if result and result.get("success"):
                state["audio_path"] = result["audio_path"]
                state["audio_duration"] = float(result.get("duration", 0.0) or 0.0)
                state["subtitle_timestamps"] = self._generate_timestamps(
                    clean_text, float(result.get("duration", 0.0) or 0.0)
                )
                state["tts_preset_used"] = preset_id
            else:
                logger.warning("TTS synthesis failed: %s", result.get("error") if result else "no result")
                state["agent_status"]["audio"] = "failed"
        else:
            audio_paths: list[str] = []
            timestamps: list[dict[str, Any]] = []
            current_time = 0.0
            pause_between = float(preset_cfg.get("pause_between_sentences", 0.0) or 0.0)

            for i, segment in enumerate(segments):
                result = qwen_tts_synthesize(segment, **tts_kwargs)
                if result and result.get("success"):
                    audio_paths.append(result["audio_path"])
                    seg_duration = float(result.get("duration", len(segment) / 4.0) or 0.0)
                    seg_timestamps = self._generate_timestamps(segment, seg_duration)
                    for ts in seg_timestamps:
                        ts["start"] = round(float(ts.get("start", 0.0)) + current_time, 2)
                        ts["end"] = round(float(ts.get("end", 0.0)) + current_time, 2)
                        timestamps.append(ts)
                    current_time += seg_duration + pause_between

            if audio_paths:
                if len(audio_paths) > 1:
                    ensure_dirs()
                    merged_path = str(AUDIO_OUTPUT_DIR / f"tts_merged_{int(time.time())}.wav")
                    final_path = audio_merge(audio_paths, merged_path)
                else:
                    final_path = audio_paths[0]
                state["audio_path"] = final_path
                state["audio_duration"] = round(current_time, 2)
                state["subtitle_timestamps"] = timestamps
                state["tts_preset_used"] = preset_id

        # F2: 音轨合成到视频（若有视频且音频存在）
        if state.get("audio_path") and (state.get("generated_videos") or []):
            try:
                mixed = self._mix_audio_to_video(
                    video_path=state["generated_videos"][0],
                    audio_path=state["audio_path"],
                )
                if mixed and Path(mixed).exists():
                    state["generated_videos"][0] = mixed
                    state["trace"].append({
                        "tool": "mix_audio_to_video",
                        "input": f"video={Path(state['generated_videos'][0]).name}, audio={Path(state['audio_path']).name}",
                        "output": mixed,
                    })
            except Exception as e:
                logger.warning("音轨合成视频失败（不阻塞主流程）：%s", e)

        state["agent_status"]["audio"] = "done" if state.get("audio_path") else "failed"
        state["trace"].append({
            "tool": "audio_agent",
            "input": f"preset={preset_id}, text_len={len(clean_text)}, segments={len(segments)}",
            "output": (
                f"audio={'yes' if state.get('audio_path') else 'no'}, "
                f"duration={float(state.get('audio_duration', 0.0) or 0.0):.1f}s"
            ),
        })

        state["current_phase"] = "audio_done"
        logger.info(
            "AudioAgent done: preset=%s, audio=%s, duration=%.1fs, segments=%d",
            preset_id,
            bool(state.get("audio_path")),
            float(state.get("audio_duration", 0.0) or 0.0),
            len(segments),
        )
        return state

    # ------------------------------------------------------------------
    @staticmethod
    def _clean_text_for_tts(text: str) -> str:
        text = re.sub(r"\[图片\d+:\s*[^\]]*\]", "", text)
        text = re.sub(r"\[图表\d+:\s*[^\]]*\]", "", text)
        text = re.sub(r"\[视频\d+:\s*[^\]]*\]", "", text)
        text = re.sub(r"!\[[^\]]*\]\([^\)]*\)", "", text)  # markdown图片
        text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
        text = re.sub(r"#{1,6}\s*", "", text)
        text = re.sub(r"```[\s\S]*?```", "", text)
        text = re.sub(r"`([^`]+)`", r"\1", text)
        text = re.sub(r"\n---\n📎.*$", "", text, flags=re.DOTALL)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def _split_text(text: str, max_chars: int = 220) -> list[str]:
        if len(text) <= max_chars:
            return [text]
        segments: list[str] = []
        sentences = re.split(r"([。！？!?；;\n]+)", text)
        current = ""
        for i in range(0, len(sentences) - 1, 2):
            sentence = sentences[i] + (sentences[i + 1] if i + 1 < len(sentences) else "")
            if len(current) + len(sentence) <= max_chars:
                current += sentence
            else:
                if current:
                    segments.append(current)
                current = sentence
        if current:
            segments.append(current)
        return segments

    @staticmethod
    def _generate_timestamps(text: str, duration: float) -> list[dict[str, Any]]:
        sentences = re.split(r"([。！？!?；;\n]+)", text)
        clean_sentences: list[str] = []
        for i in range(0, len(sentences) - 1, 2):
            s = (sentences[i] + (sentences[i + 1] if i + 1 < len(sentences) else "")).strip()
            if s:
                clean_sentences.append(s)
        if not clean_sentences:
            clean_sentences = [text]
        total_chars = sum(len(s) for s in clean_sentences)
        if total_chars == 0:
            return [{"text": text, "start": 0.0, "end": float(duration)}]
        current_time = 0.0
        out = []
        for sentence in clean_sentences:
            seg_dur = (len(sentence) / total_chars) * float(duration)
            out.append({
                "text": sentence,
                "start": round(current_time, 2),
                "end": round(current_time + seg_dur, 2),
            })
            current_time += seg_dur
        return out

    @staticmethod
    def _mix_audio_to_video(*, video_path: str, audio_path: str) -> str | None:
        """F2: 用moviepy将TTS音轨合成到视频（视频原音轨如果存在则压低音量）。"""
        if not Path(video_path).exists() or not Path(audio_path).exists():
            return None
        try:
            import imageio_ffmpeg
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_exe = None
        try:
            from moviepy import VideoFileClip, AudioFileClip, CompositeAudioClip  # type: ignore
            vclip = VideoFileClip(video_path)
            aclip = AudioFileClip(audio_path)
            # 如果原视频有音轨，降为15%做背景；否则直接用TTS
            if vclip.audio is not None:
                try:
                    bg_audio = vclip.audio.volumex(0.15)
                    final_audio = CompositeAudioClip([aclip, bg_audio]).subclip(0, min(aclip.duration, vclip.duration))
                except Exception:
                    final_audio = aclip.subclip(0, min(aclip.duration, vclip.duration))
            else:
                final_audio = aclip.subclip(0, min(aclip.duration, vclip.duration))
            final_clip = vclip.with_audio(final_audio)
            target = str(Path(video_path).with_name(Path(video_path).stem + "_with_audio.mp4"))
            final_clip.write_videofile(
                target,
                fps=24, codec="libx264", audio_codec="aac",
                preset="medium", ffmpeg_params=["-pix_fmt", "yuv420p"],
                logger=None, ffmpeg_executable=ffmpeg_exe,
            )
            try:
                final_clip.close()
                vclip.close()
                aclip.close()
            except Exception:
                pass
            return target
        except Exception as e:
            logger.warning("moviepy音轨合成失败：%s", e)
            return None
