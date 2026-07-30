"""Environment configuration management.

Supports dev/staging/prod environments with layered configuration.
Configuration priority: defaults < .env.{env} < .env < system env
"""
from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Any


class Environment(str, Enum):
    DEV = "development"
    STAGING = "staging"
    PROD = "production"

    @property
    def is_dev(self) -> bool:
        return self == Environment.DEV

    @property
    def is_prod(self) -> bool:
        return self == Environment.PROD


def get_environment() -> Environment:
    """Get current environment from ENV variable."""
    env_name = os.getenv("APP_ENV", "development").lower()
    for env in Environment:
        if env.value == env_name or env.name.lower() == env_name:
            return env
    return Environment.DEV


def load_environment_file(env: Environment | None = None) -> Path | None:
    """Load environment-specific .env file.

    Searches in order:
    1. .env.{current_env} (e.g., .env.production)
    2. .env (base config)
    """
    from dotenv import load_dotenv

    base_dir = Path(__file__).resolve().parent.parent
    env = env or get_environment()

    env_file = base_dir / f".env.{env.name.lower()}"
    if env_file.exists():
        load_dotenv(env_file, override=False)
        return env_file

    base_env = base_dir / ".env"
    if base_env.exists():
        load_dotenv(base_env, override=False)
        return base_env

    return None