"""Core application utilities."""

from .knowledge_manager import KnowledgeManager, get_knowledge_manager
from .knowledge_ingestion import KnowledgeIngestionService, IngestionResult, get_ingestion_service

__all__ = [
    "KnowledgeManager",
    "KnowledgeIngestionService",
    "IngestionResult",
    "get_knowledge_manager",
    "get_ingestion_service",
]
