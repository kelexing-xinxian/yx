# Operations Guide

## One-Click Startup

### Local (Windows, Milvus Lite)

```bat
start_all.bat
```

Runs: `.env` check → data dirs → `project_doctor.py` → `python app.py`

Stop stale processes (Milvus Lite lock):

```bat
stop_all.bat
```

### Docker Full Stack

```bash
cp .env.docker.example .env   # fill secrets; MYSQL_PASSWORD = MYSQL_ROOT_PASSWORD
docker compose up -d --build
# Windows: deploy\deploy.bat
# Linux:   bash deploy/deploy.sh
```

Services started: **app** (7860), **mysql** (3306), **milvus** + etcd + minio (19530).

Compose sets `USE_MILVUS_LITE=false` and `MILVUS_URI=http://milvus:19530` for the app container.

First boot may take 1–3 minutes while BGE weights download inside the app container.

## Project Doctor

Run:

```bash
python -B project_doctor.py
```

JSON output:

```bash
python -B project_doctor.py --json
```

Exit codes:

- `0`: no error-level checks failed
- `1`: at least one required check failed

The doctor command does not start Gradio, load embedding models, connect to
Milvus, or call external APIs. It checks configuration, writable data
directories, and whether key Python modules are available.

## Python Tests

Run:

```bash
python -B -m pytest -q
```

Pytest cache is disabled in `pytest.ini` because some local worktrees can have
locked cache directories on Windows.

## Typical Missing Dependencies

If `project_doctor.py` reports missing required dependencies, install:

```bash
pip install -r requirements.txt
```

Optional dependencies are reported as warnings because some features only need
them when enabled:

- `langchain` / `langchain_openai`: agent paradigms
- `pymilvus`: Milvus vector storage
- `FlagEmbedding` / `torch`: local BGE embeddings
- `pymysql`: MySQL persistence
- `duckduckgo_search`: web search supplement
