"""Unified configuration loaded from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


def _env_str(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return default if value is None else value.strip()


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    return Path(value.strip()) if value and value.strip() else default


# MinerU
MINERU_API_TOKEN = _env_str("MINERU_API_TOKEN")
MINERU_API_BASE = _env_str("MINERU_API_BASE", "https://mineru.net/api/v4")
MINERU_MODEL_VERSION = _env_str("MINERU_MODEL_VERSION", "vlm")

# BGE
BGE_MODEL_ID = _env_str("BGE_MODEL_ID", "BAAI/bge-large-zh-v1.5")
BGE_MODEL_DIR = _env_path("BGE_MODEL_DIR", BASE_DIR / "models" / "bge-large-zh-v1.5")
BGE_BATCH_SIZE = _env_int("BGE_BATCH_SIZE", 32)
BGE_USE_FP16 = _env_bool("BGE_USE_FP16", True)
BGE_QUERY_CACHE_SIZE = _env_int("BGE_QUERY_CACHE_SIZE", 256)
BGE_DIM = 1024

# Milvus
MILVUS_URI = _env_str("MILVUS_URI")
MILVUS_TOKEN = _env_str("MILVUS_TOKEN")
MILVUS_COLLECTION = _env_str("MILVUS_COLLECTION", "rag_knowledge_base")
MILVUS_LITE_PATH = _env_path("MILVUS_LITE_PATH", BASE_DIR / "data" / "milvus.db")
MILVUS_INDEX_TYPE = _env_str("MILVUS_INDEX_TYPE", "IVF_FLAT")  # FLAT | IVF_FLAT | HNSW
MILVUS_METRIC_TYPE = _env_str("MILVUS_METRIC_TYPE", "COSINE")
# Lite when explicitly enabled, or when no valid remote URI is configured.
# Standalone Milvus (Docker) does not require MILVUS_TOKEN.
USE_MILVUS_LITE = _env_bool("USE_MILVUS_LITE", False) or (
    not MILVUS_URI or "xxx" in MILVUS_URI
)

# Chunking
CHUNK_SIZE = _env_int("CHUNK_SIZE", 500)
CHUNK_OVERLAP = _env_int("CHUNK_OVERLAP", 50)
MIN_CHUNK_LENGTH = _env_int("MIN_CHUNK_LENGTH", 20)

# Data paths
DATA_RAW_DIR = _env_path("DATA_RAW_DIR", BASE_DIR / "data" / "raw")
DATA_MARKDOWN_DIR = _env_path("DATA_MARKDOWN_DIR", BASE_DIR / "data" / "markdown")
DATA_CHUNKS_DIR = _env_path("DATA_CHUNKS_DIR", BASE_DIR / "data" / "chunks")
DATA_MEMORY_DIR = _env_path("DATA_MEMORY_DIR", BASE_DIR / "data" / "memory")

# DeepSeek LLM
DEEPSEEK_API_KEY = _env_str("DEEPSEEK_API_KEY")
DEEPSEEK_API_URL = _env_str("DEEPSEEK_API_URL", "https://api.deepseek.com/chat/completions")
DEEPSEEK_MODEL = _env_str("DEEPSEEK_MODEL", "deepseek-v4-pro")
# DeepSeek 多模态模型（用于图片描述/OCR增强）
DEEPSEEK_VL_MODEL = _env_str("DEEPSEEK_VL_MODEL", "deepseek-vl2")

# TTS voice presets: 磁性女声播音腔的 3 套候选（方案决策点5：允许切换预设）
TTS_VOICE_PRESETS: dict[str, dict] = {
    "female_magnetic_anchor": {
        "voice": "磁性女性播音员",
        "description": "一位声音沉稳、富有磁性的女性播音员，语速适中，吐字清晰，专业正式，适合朗读产品说明书、操作指南",
        "speed": 1.0,
        "pitch": 0,
        "volume": 1.0,
        "pause_between_sentences": 0.3,
        "zhcn_voice_fallback": "zh-CN-XiaoxiaoNeural",
    },
    "female_soft_anchor": {
        "voice": "亲和女性讲解员",
        "description": "一位嗓音柔美、亲切自然的女性讲解员，略带播音腔，语速稍慢，适合新手教学与科普",
        "speed": 0.95,
        "pitch": 1,
        "volume": 1.0,
        "pause_between_sentences": 0.35,
        "zhcn_voice_fallback": "zh-CN-XiaoyouNeural",
    },
    "female_pro_host": {
        "voice": "专业女主持人",
        "description": "一位声音明亮、专业干练的女主持人，节奏感强，重点突出，适合产品介绍与功能演示",
        "speed": 1.05,
        "pitch": 1,
        "volume": 1.05,
        "pause_between_sentences": 0.25,
        "zhcn_voice_fallback": "zh-CN-XiaoyiNeural",
    },
}
TTS_DEFAULT_PRESET = _env_str("TTS_DEFAULT_PRESET", "female_magnetic_anchor")

# 多Agent 充分性评估阈值（三维独立）
COMPLETENESS_TEXT_THRESHOLD = _env_float("COMPLETENESS_TEXT_THRESHOLD", 0.7)
COMPLETENESS_IMAGE_THRESHOLD = _env_float("COMPLETENESS_IMAGE_THRESHOLD", 0.5)
COMPLETENESS_VIDEO_THRESHOLD = _env_float("COMPLETENESS_VIDEO_THRESHOLD", 0.6)  # 兼容保留名
COMPLETENESS_SCRIPT_THRESHOLD = _env_float(
    "COMPLETENESS_SCRIPT_THRESHOLD", COMPLETENESS_VIDEO_THRESHOLD
)  # 视频脚本素材充分度（orchestrator 三维评分使用）

# ffmpeg 路径（未安装时自动下载便携版到此目录）
FFMPEG_DIR = _env_path("FFMPEG_DIR", BASE_DIR / "bin" / "ffmpeg")
FFMPEG_EXE = _env_path("FFMPEG_EXE", FFMPEG_DIR / "bin" / "ffmpeg.exe")
FFPROBE_EXE = _env_path("FFPROBE_EXE", FFMPEG_DIR / "bin" / "ffprobe.exe")

# 知识库图片元数据 & 向量索引
KB_IMAGES_METADATA_FILE = _env_path("KB_IMAGES_METADATA_FILE", BASE_DIR / "data" / "kb_image_metadata.jsonl")
KB_IMAGES_COLLECTION = _env_str("KB_IMAGES_COLLECTION", MILVUS_COLLECTION + "_images")
USE_KB_IMAGE_INDEX = _env_bool("USE_KB_IMAGE_INDEX", True)

DEEPSEEK_TEMPERATURE = _env_float("DEEPSEEK_TEMPERATURE", 0.3)

# MinerU polling
MINERU_POLL_INTERVAL = _env_int("MINERU_POLL_INTERVAL", 5)
MINERU_POLL_TIMEOUT = _env_int("MINERU_POLL_TIMEOUT", 600)

# Assistant / Web UI
RAG_TOP_K = _env_int("RAG_TOP_K", 5)
SEARCH_PAGE_SIZE = _env_int("SEARCH_PAGE_SIZE", 5)
RERANK_CANDIDATE_MULTIPLIER = _env_int("RERANK_CANDIDATE_MULTIPLIER", 2)
RERANK_POOL_MAX = _env_int("RERANK_POOL_MAX", 30)
RERANK_SCORE_ALPHA = _env_float("RERANK_SCORE_ALPHA", 0.7)
RERANK_MIN_SCORE = _env_float("RERANK_MIN_SCORE", 0.35)
RETRIEVAL_CACHE_TTL = _env_int("RETRIEVAL_CACHE_TTL", 300)
RETRIEVAL_CACHE_ENABLED = _env_bool("RETRIEVAL_CACHE_ENABLED", True)
EXCLUDE_TEST_DOCS_DEFAULT = _env_bool("EXCLUDE_TEST_DOCS_DEFAULT", True)
MILVUS_IVF_NLIST = _env_int("MILVUS_IVF_NLIST", 128)
GRADIO_SERVER_PORT = _env_int("GRADIO_SERVER_PORT", 7860)
GRADIO_DARK_MODE = _env_str("GRADIO_DARK_MODE", "auto").lower()  # "auto" | "light" | "dark"
GRADIO_SHARE = _env_bool("GRADIO_SHARE", False)

# LangChain agent
AGENT_DEFAULT_PARADIGM = _env_str("AGENT_DEFAULT_PARADIGM", "auto").lower()
AGENT_ENABLE_WEB = _env_bool("AGENT_ENABLE_WEB", True)
AGENT_FAST_SCORE_THRESHOLD = _env_float("AGENT_FAST_SCORE_THRESHOLD", 0.45)
AGENT_FAST_STRONG_THRESHOLD = _env_float("AGENT_FAST_STRONG_THRESHOLD", 0.55)
AGENT_KB_SUFFICIENT_THRESHOLD = _env_float("AGENT_KB_SUFFICIENT_THRESHOLD", 0.40)
AGENT_HYBRID_WEB_ENABLED = _env_bool("AGENT_HYBRID_WEB_ENABLED", True)
AGENT_REQUEST_TIMEOUT = _env_int("AGENT_REQUEST_TIMEOUT", 90)
AGENT_CHAT_MAX_TOKENS = _env_int("AGENT_CHAT_MAX_TOKENS", 1024)
AGENT_WEB_SEARCH_TIMEOUT = _env_int("AGENT_WEB_SEARCH_TIMEOUT", 4)
AGENT_CHAT_TOP_K = _env_int("AGENT_CHAT_TOP_K", 3)
AGENT_CHAT_STRATEGY = _env_str("AGENT_CHAT_STRATEGY", "standard").lower()

# Multi-Agent mode ("multi" or "single")
ASSISTANT_MODE = _env_str("ASSISTANT_MODE", "multi")

# Baidu Search API (百度智能云搜索)
BAIDU_API_KEY = _env_str("BAIDU_API_KEY")
BAIDU_SECRET_KEY = _env_str("BAIDU_SECRET_KEY")
BAIDU_SEARCH_API_URL = _env_str(
    "BAIDU_SEARCH_API_URL",
    "https://aip.baidubce.com/rpc/2.0/ai_custom/v1/wenxinworkshop/search",
)
BAIDU_OCR_API_URL = _env_str(
    "BAIDU_OCR_API_URL",
    "https://aip.baidubce.com/rest/2.0/ocr/v1/general_basic",
)

# ModelScope API (TTS + Image Generation)
MODELSCOPE_API_TOKEN = _env_str("MODELSCOPE_API_TOKEN")
MODELSCOPE_TTS_MODEL = _env_str(
    "MODELSCOPE_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
)
MODELSCOPE_IMAGE_MODEL = _env_str(
    "MODELSCOPE_IMAGE_MODEL", "Tongyi-MAI/Z-Image-Turbo"
)

# Alibaba Cloud Bailian (备用图片生成)
DASHSCOPE_API_KEY = _env_str("DASHSCOPE_API_KEY")

# Multi-Agent orchestration
MULTI_AGENT_MAX_ITERATIONS = _env_int("MULTI_AGENT_MAX_ITERATIONS", 3)
MULTI_AGENT_COMPLETENESS_THRESHOLD = _env_float("MULTI_AGENT_COMPLETENESS_THRESHOLD", 0.7)
MULTI_AGENT_AGENT_TIMEOUT = _env_int("MULTI_AGENT_AGENT_TIMEOUT", 120)
MULTI_AGENT_ENABLE_TTS = _env_bool("MULTI_AGENT_ENABLE_TTS", True)
MULTI_AGENT_ENABLE_IMAGE_GEN = _env_bool("MULTI_AGENT_ENABLE_IMAGE_GEN", True)
MULTI_AGENT_ENABLE_VIDEO_GEN = _env_bool("MULTI_AGENT_ENABLE_VIDEO_GEN", True)
MULTI_AGENT_MAX_GEN_IMAGES = _env_int("MULTI_AGENT_MAX_GEN_IMAGES", 3)
MULTI_AGENT_MAX_GEN_VIDEOS = _env_int("MULTI_AGENT_MAX_GEN_VIDEOS", 1)

# Alibaba Cloud Bailian Video Generation (Tongyi Wanxiang)
DASHSCOPE_VIDEO_MODEL = _env_str("DASHSCOPE_VIDEO_MODEL", "wan2.7-t2v")
DASHSCOPE_VIDEO_DURATION = _env_int("DASHSCOPE_VIDEO_DURATION", 5)
DASHSCOPE_VIDEO_RESOLUTION = _env_str("DASHSCOPE_VIDEO_RESOLUTION", "720P")
DASHSCOPE_VIDEO_POLL_INTERVAL = _env_int("DASHSCOPE_VIDEO_POLL_INTERVAL", 5)
DASHSCOPE_VIDEO_POLL_MAX = _env_int("DASHSCOPE_VIDEO_POLL_MAX", 60)

# Output directories for generated media
MEDIA_OUTPUT_DIR = _env_path("MEDIA_OUTPUT_DIR", BASE_DIR / "data" / "media")
AUDIO_OUTPUT_DIR = _env_path("AUDIO_OUTPUT_DIR", MEDIA_OUTPUT_DIR / "audio")
IMAGE_OUTPUT_DIR = _env_path("IMAGE_OUTPUT_DIR", MEDIA_OUTPUT_DIR / "images")
VIDEO_OUTPUT_DIR = _env_path("VIDEO_OUTPUT_DIR", MEDIA_OUTPUT_DIR / "videos")
# 用户上传图片 + 百度图搜下载落地目录（依赖MEDIA_OUTPUT_DIR，须放在后面）
WEB_IMAGES_DIR = _env_path("WEB_IMAGES_DIR", MEDIA_OUTPUT_DIR / "web_images")
USER_IMAGES_DIR = _env_path("USER_IMAGES_DIR", MEDIA_OUTPUT_DIR / "user_images")
KB_IMAGES_DIR = _env_path("KB_IMAGES_DIR", MEDIA_OUTPUT_DIR / "kb_images")

# MySQL — original data persistence
MYSQL_HOST = _env_str("MYSQL_HOST", "localhost")
MYSQL_PORT = _env_int("MYSQL_PORT", 3306)
MYSQL_USER = _env_str("MYSQL_USER", "root")
MYSQL_PASSWORD = _env_str("MYSQL_PASSWORD")
MYSQL_DATABASE = _env_str("MYSQL_DATABASE", "yingjianzhushou")
MYSQL_CHARSET = _env_str("MYSQL_CHARSET", "utf8mb4")
USE_MYSQL = _env_bool("USE_MYSQL", True) and bool(MYSQL_PASSWORD)


def ensure_dirs() -> None:
    """Create required data directories if they do not exist."""
    for d in (
        DATA_RAW_DIR, DATA_MARKDOWN_DIR, DATA_CHUNKS_DIR, DATA_MEMORY_DIR, BGE_MODEL_DIR,
        MEDIA_OUTPUT_DIR, AUDIO_OUTPUT_DIR, IMAGE_OUTPUT_DIR, VIDEO_OUTPUT_DIR,
        WEB_IMAGES_DIR, USER_IMAGES_DIR, KB_IMAGES_DIR, FFMPEG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
    if USE_MILVUS_LITE:
        MILVUS_LITE_PATH.parent.mkdir(parents=True, exist_ok=True)
