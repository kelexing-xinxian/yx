# Multi-stage Dockerfile for Hardware Manual RAG Agent
# Stage 1: Builder - install dependencies
FROM python:3.11-slim as builder

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# Stage 2: Runtime
FROM python:3.11-slim

WORKDIR /app

# Create non-root user for security
RUN groupadd -r appuser && useradd -r -g appuser appuser

# Copy installed dependencies from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY . .

# Create required directories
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

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=production \
    GRADIO_SERVER_PORT=7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "
import sys
sys.path.insert(0, '/app')
from src.api.health import get_health_response
result = get_health_response()
sys.exit(0 if result['status'] in ('healthy', 'degraded') else 1)
"

# Expose port
EXPOSE 7860

# Switch to non-root user
USER appuser

# Default command
CMD ["python", "app.py"]