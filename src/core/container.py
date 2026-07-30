"""Application container - centralized dependency injection.

Provides lazy-initialized singletons for all core services.
"""
from __future__ import annotations

import logging
from typing import Any

from config.settings import ensure_dirs

logger = logging.getLogger(__name__)


class Application:
    """Central application container.
    
    Manages service lifecycle and provides dependency injection.
    All services are lazily initialized on first access.
    
    Usage:
        app = Application.get_instance()
        retriever = app.retriever
        assistant = app.assistant
    """
    
    _instance: Application | None = None
    
    def __init__(self) -> None:
        self._retriever = None
        self._pipeline = None
        self._catalog = None
        self._assistant = None
        self._manager = None
        self._initialized = False
    
    @classmethod
    def get_instance(cls) -> Application:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    @classmethod
    def reset(cls) -> None:
        cls._instance = None
    
    def initialize(self) -> "Application":
        """Initialize all required directories and services."""
        if self._initialized:
            return self
        ensure_dirs()
        self._initialized = True
        logger.info("Application initialized")
        return self
    
    @property
    def retriever(self):
        if self._retriever is None:
            from src.rag.retriever import RAGRetriever
            self._retriever = RAGRetriever()
        return self._retriever
    
    @property
    def pipeline(self):
        if self._pipeline is None:
            from src.pipeline.ingest import IngestPipeline
            self._pipeline = IngestPipeline(store=self.retriever.store)
        return self._pipeline
    
    @property
    def catalog(self):
        if self._catalog is None:
            from src.storage.document_catalog import DocumentCatalog
            self._catalog = DocumentCatalog()
        return self._catalog
    
    @property
    def assistant(self):
        if self._assistant is None:
            from src.assistant.hardware_assistant import HardwareAssistant
            self._assistant = HardwareAssistant(
                retriever=self.retriever,
                catalog=self.catalog,
            )
        return self._assistant
    
    @property
    def manager(self):
        if self._manager is None:
            from src.multiagent.manager import MultiAgentManager
            self._manager = MultiAgentManager(retriever=self.retriever)
        return self._manager
    
    def get_service(self, service_name: str) -> Any:
        """Get a service by name."""
        services = {
            "retriever": self.retriever,
            "pipeline": self.pipeline,
            "catalog": self.catalog,
            "assistant": self.assistant,
            "manager": self.manager,
        }
        if service_name not in services:
            raise ValueError(f"Unknown service: {service_name}")
        return services[service_name]