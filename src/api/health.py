"""Health check API endpoint."""
from __future__ import annotations

import time
from typing import Any

from src.core.container import Application
from src.services.health_service import HealthService


def get_health_response() -> dict[str, Any]:
    """Get comprehensive health check response.

    Returns:
        Health check status with component details
    """
    app = Application.get_instance()
    health_svc = HealthService(app)

    start = time.time()
    result = health_svc.check()
    result["response_time_ms"] = round((time.time() - start) * 1000, 1)

    return result


def get_ready_response() -> dict[str, Any]:
    """Get readiness check - verifies critical dependencies.

    Returns:
        Readiness status (ready/not_ready)
    """
    health = get_health_response()

    critical_services = ["llm", "vector_store", "knowledge_base"]
    critical_ok = all(
        health["checks"].get(s, {}).get("status") in ("ok", "warn")
        for s in critical_services
    )

    return {
        "status": "ready" if critical_ok else "not_ready",
        "checks": {s: health["checks"].get(s, {}) for s in critical_services},
    }


def get_info_response() -> dict[str, Any]:
    """Get application information.

    Returns:
        Application metadata and version info
    """
    from config.environments import get_environment

    return {
        "name": "Hardware Manual RAG Agent",
        "version": "2.0.0",
        "environment": get_environment().value,
        "endpoints": {
            "health": "/health",
            "ready": "/ready",
            "info": "/info",
        },
    }