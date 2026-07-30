# Operations Guide

This project now includes a lightweight doctor command for setup checks.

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
