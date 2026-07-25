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
BGE_QUERY_CACHE_SIZE = int(os.getenv("BGE_QUERY_CACHE_SIZE", "256"))
BGE_DIM = 1024

# Milvus
MILVUS_URI = os.getenv("MILVUS_URI", "")
MILVUS_TOKEN = os.getenv("MILVUS_TOKEN", "")
MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION", "rag_knowledge_base")
MILVUS_LITE_PATH = Path(os.getenv("MILVUS_LITE_PATH", str(BASE_DIR / "data" / "milvus.db")))
MILVUS_INDEX_TYPE = os.getenv("MILVUS_INDEX_TYPE", "IVF_FLAT")  # FLAT | IVF_FLAT | HNSW
MILVUS_METRIC_TYPE = os.getenv("MILVUS_METRIC_TYPE", "COSINE")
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
DATA_MEMORY_DIR = Path(os.getenv("DATA_MEMORY_DIR", str(BASE_DIR / "data" / "memory")))

# DeepSeek LLM
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_API_URL = os.getenv("DEEPSEEK_API_URL", "https://api.deepseek.com/chat/completions")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
DEEPSEEK_TEMPERATURE = float(os.getenv("DEEPSEEK_TEMPERATURE", "0.3"))

# MinerU polling
MINERU_POLL_INTERVAL = int(os.getenv("MINERU_POLL_INTERVAL", "5"))
MINERU_POLL_TIMEOUT = int(os.getenv("MINERU_POLL_TIMEOUT", "600"))

# Assistant / Web UI
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "5"))
SEARCH_PAGE_SIZE = int(os.getenv("SEARCH_PAGE_SIZE", "5"))
RERANK_CANDIDATE_MULTIPLIER = int(os.getenv("RERANK_CANDIDATE_MULTIPLIER", "2"))
RERANK_POOL_MAX = int(os.getenv("RERANK_POOL_MAX", "30"))
RERANK_SCORE_ALPHA = float(os.getenv("RERANK_SCORE_ALPHA", "0.7"))
RERANK_MIN_SCORE = float(os.getenv("RERANK_MIN_SCORE", "0.35"))
RETRIEVAL_CACHE_TTL = int(os.getenv("RETRIEVAL_CACHE_TTL", "300"))
RETRIEVAL_CACHE_ENABLED = os.getenv("RETRIEVAL_CACHE_ENABLED", "true").lower() == "true"
EXCLUDE_TEST_DOCS_DEFAULT = os.getenv("EXCLUDE_TEST_DOCS_DEFAULT", "true").lower() == "true"
MILVUS_IVF_NLIST = int(os.getenv("MILVUS_IVF_NLIST", "128"))
GRADIO_SERVER_PORT = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
GRADIO_DARK_MODE = os.getenv("GRADIO_DARK_MODE", "auto").lower()  # "auto" | "light" | "dark"
GRADIO_SHARE = os.getenv("GRADIO_SHARE", "false").lower() == "true"

# LangChain agent
AGENT_DEFAULT_PARADIGM = os.getenv("AGENT_DEFAULT_PARADIGM", "auto").strip().lower()
AGENT_ENABLE_WEB = os.getenv("AGENT_ENABLE_WEB", "true").lower() == "true"
AGENT_FAST_SCORE_THRESHOLD = float(os.getenv("AGENT_FAST_SCORE_THRESHOLD", "0.45"))
AGENT_FAST_STRONG_THRESHOLD = float(os.getenv("AGENT_FAST_STRONG_THRESHOLD", "0.55"))
AGENT_KB_SUFFICIENT_THRESHOLD = float(os.getenv("AGENT_KB_SUFFICIENT_THRESHOLD", "0.40"))
AGENT_HYBRID_WEB_ENABLED = os.getenv("AGENT_HYBRID_WEB_ENABLED", "true").lower() == "true"
AGENT_REQUEST_TIMEOUT = int(os.getenv("AGENT_REQUEST_TIMEOUT", "90"))
AGENT_CHAT_MAX_TOKENS = int(os.getenv("AGENT_CHAT_MAX_TOKENS", "1024"))
AGENT_WEB_SEARCH_TIMEOUT = int(os.getenv("AGENT_WEB_SEARCH_TIMEOUT", "8"))
AGENT_CHAT_TOP_K = int(os.getenv("AGENT_CHAT_TOP_K", "3"))
AGENT_CHAT_STRATEGY = os.getenv("AGENT_CHAT_STRATEGY", "standard").strip().lower()

# MySQL — original data persistence
MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "yingjianzhushou")
MYSQL_CHARSET = os.getenv("MYSQL_CHARSET", "utf8mb4")
USE_MYSQL = os.getenv("USE_MYSQL", "true").lower() == "true" and bool(MYSQL_PASSWORD.strip())


def ensure_dirs() -> None:
    """Create required data directories if they do not exist."""
    for d in (DATA_RAW_DIR, DATA_MARKDOWN_DIR, DATA_CHUNKS_DIR, DATA_MEMORY_DIR, BGE_MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
    if USE_MILVUS_LITE:
        MILVUS_LITE_PATH.parent.mkdir(parents=True, exist_ok=True)
