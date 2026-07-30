"""Tool modules for multi-agent system."""

from src.multiagent.tools.baidu_search import baidu_web_search
from src.multiagent.tools.baidu_image_search import baidu_image_search
from src.multiagent.tools.ocr_tool import ocr_recognize
from src.multiagent.tools.tts_tool import qwen_tts_synthesize
from src.multiagent.tools.image_gen_tool import generate_image
from src.multiagent.tools.chart_gen_tool import generate_chart
from src.multiagent.tools.video_gen_tool import generate_video

__all__ = [
    "baidu_web_search",
    "baidu_image_search",
    "ocr_recognize",
    "qwen_tts_synthesize",
    "generate_image",
    "generate_chart",
    "generate_video",
]
