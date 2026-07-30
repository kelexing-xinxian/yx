#!/bin/bash
# Enterprise deployment script for Hardware Manual RAG Agent
set -euo pipefail

echo "=== Hardware Manual RAG Agent Deployment ==="

# Check prerequisites
command -v docker >/dev/null 2>&1 || { echo "Error: Docker not installed"; exit 1; }
command -v docker-compose >/dev/null 2>&1 || command -v docker compose >/dev/null 2>&1 || { echo "Error: Docker Compose not installed"; exit 1; }

# Load environment variables
if [ -f .env.production ]; then
    echo "Loading production configuration..."
    export $(grep -v '^#' .env.production | xargs)
fi

# Build and start services
echo "Building Docker image..."
docker-compose build --no-cache

echo "Starting services..."
docker-compose up -d

# Wait for application to be ready
echo "Waiting for application to start..."
sleep 10

# Check health
echo "Checking application health..."
HEALTH=$(docker-compose exec app python -c "
import sys
sys.path.insert(0, '/app')
from src.api.health import get_health_response
import json
print(json.dumps(get_health_response(), indent=2, ensure_ascii=False))
")
echo "$HEALTH"

echo ""
echo "=== Deployment Complete ==="
echo "Application URL: http://localhost:${GRADIO_PORT:-7860}"
echo "Monitor: docker-compose logs -f app"