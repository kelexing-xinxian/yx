#!/bin/bash
# Enterprise deployment script for Hardware Manual RAG Agent
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== Hardware Manual RAG Agent Deployment ==="

command -v docker >/dev/null 2>&1 || { echo "Error: Docker not installed"; exit 1; }
docker compose version >/dev/null 2>&1 || { echo "Error: docker compose not available"; exit 1; }

if [ -f .env.production ] && [ ! -f .env ]; then
    echo "Copying .env.production -> .env"
    cp .env.production .env
elif [ -f .env.docker.example ] && [ ! -f .env ]; then
    echo "Copying .env.docker.example -> .env (please edit secrets before production use)"
    cp .env.docker.example .env
fi

if [ ! -f .env ]; then
    echo "Error: missing .env — copy .env.docker.example and fill in API keys"
    exit 1
fi

echo "Building Docker image..."
docker compose build

echo "Starting full stack (MySQL + Milvus + App)..."
docker compose up -d

echo "Waiting for services to become ready..."
sleep 20

echo "Checking application health..."
docker compose exec -T app python -c "
import sys
sys.path.insert(0, '/app')
from src.api.health import get_health_response
import json
print(json.dumps(get_health_response(), indent=2, ensure_ascii=False))
" || echo "Health check pending — first boot may take 1-3 min for BGE model download."

echo ""
echo "=== Deployment Complete ==="
echo "Application URL: http://localhost:${GRADIO_PORT:-7860}"
echo "Logs: docker compose logs -f app"
echo "Stop: docker compose down"
