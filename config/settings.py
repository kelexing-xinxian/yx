"""Unified configuration loaded from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

# MinerU
MINERU_API_TOKEN = os.getenv("MINERU_API_TOKEN", "")
MINERU_API_BASE = os.getenv("MINERU_API_BASE", "https://mineru.net/api/v4")
MINERU_MODEL_VERSION = os.getenv("MINERU_MODEL_VERSION", "vlm")

# BGE
BGE_MODEL_ID = os.getenv("BGE_MODEL_ID", "BAAI/bge-large-zh-v1.5")
BGE_MODEL_DIR = Path(os.getenv("BGE_MODEL_DIR", str(BASE_DIR / "models" / "bge-large-zh-v1.5")))
BGE_BATCH_SIZE = int(os.getenv("BGE_BATCH_SIZE", "32"))
BGE_USE_FP16 = os.getenv("BGE_USE_FP16", "true").lower() == "true"
BGE_DIM = 1024

# Milvus
MILVUS_URI = os.getenv("MILVUS_URI", "")
MILVUS_TOKEN = os.getenv("MILVUS_TOKEN", "")
MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION", "rag_knowledge_base")
MILVUS_LITE_PATH = Path(os.getenv("MILVUS_LITE_PATH", str(BASE_DIR / "data" / "milvus.db")))
USE_MILVUS_LITE = os.getenv("USE_MILVUS_LITE", "").lower() == "true" or (
    not MILVUS_URI or "xxx" in MILVUS_URI or MILVUS_TOKEN in ("", "your_zilliz_token")
)

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
MIN_CHUNK_LENGTH = int(os.getenv("MIN_CHUNK_LENGTH", "20"))

# Data paths
DATA_RAW_DIR = Path(os.getenv("DATA_RAW_DIR", str(BASE_DIR / "data" / "raw")))
DATA_MARKDOWN_DIR = Path(os.getenv("DATA_MARKDOWN_DIR", str(BASE_DIR / "data" / "markdown")))
DATA_CHUNKS_DIR = Path(os.getenv("DATA_CHUNKS_DIR", str(BASE_DIR / "data" / "chunks")))

# MinerU polling
MINERU_POLL_INTERVAL = int(os.getenv("MINERU_POLL_INTERVAL", "5"))
MINERU_POLL_TIMEOUT = int(os.getenv("MINERU_POLL_TIMEOUT", "600"))

# Xunfei Spark LLM
SPARK_API_URL = os.getenv(
    "SPARK_API_URL",
    "https://spark-api-open.xf-yun.com/v1/chat/completions",
)
SPARK_API_KEY = os.getenv("SPARK_API_KEY", "")
SPARK_MODEL = os.getenv("SPARK_MODEL", "generalv3.5")
SPARK_TEMPERATURE = float(os.getenv("SPARK_TEMPERATURE", "0.5"))

# Assistant
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "5"))
DATA_MEMORY_DIR = Path(os.getenv("DATA_MEMORY_DIR", str(BASE_DIR / "data" / "memory")))
GRADIO_SERVER_PORT = int(os.getenv("GRADIO_SERVER_PORT", "7860"))


def ensure_dirs() -> None:
    """Create required data directories if they do not exist."""
    for d in (DATA_RAW_DIR, DATA_MARKDOWN_DIR, DATA_CHUNKS_DIR, BGE_MODEL_DIR, DATA_MEMORY_DIR):
        d.mkdir(parents=True, exist_ok=True)
    if USE_MILVUS_LITE:
        MILVUS_LITE_PATH.parent.mkdir(parents=True, exist_ok=True)
