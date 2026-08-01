# Multi-stage Dockerfile for Hardware Manual RAG Agent
# Stage 1: Builder - install dependencies (CPU-only PyTorch for smaller/faster builds)
FROM python:3.11-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch (~200MB vs ~2GB CUDA bundle)
RUN pip install --no-cache-dir --prefix=/install \
    torch==2.5.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu

COPY requirements-docker.txt .
RUN pip install --no-cache-dir --prefix=/install \
    -r requirements-docker.txt \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple

# Stage 2: Runtime
FROM python:3.11-slim

WORKDIR /app

RUN groupadd -r appuser && useradd -r -g appuser -m appuser

COPY --from=builder /install /usr/local
COPY . .

RUN mkdir -p \
    /app/data/raw \
    /app/data/markdown \
    /app/data/chunks \
    /app/data/memory \
    /app/data/media/audio \
    /app/data/media/images \
    /app/logs \
    /app/models \
    && chown -R appuser:appuser /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=production \
    GRADIO_SERVER_PORT=7860 \
    BGE_USE_FP16=false \
    HOME=/home/appuser

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=5 \
    CMD python -c "import sys; sys.path.insert(0,'/app'); from src.api.health import get_health_response; r=get_health_response(); sys.exit(0 if r.get('status') in ('healthy','degraded') else 1)"

EXPOSE 7860

USER appuser

CMD ["python", "app.py"]
