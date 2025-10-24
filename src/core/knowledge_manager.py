"""Centralized utilities for managing the Agno knowledge base and vector store."""

from __future__ import annotations

import threading
import logging
from functools import lru_cache
from typing import Optional
import os
from agno.db.postgres import AsyncPostgresDb, PostgresDb
from agno.knowledge import Knowledge
from agno.vectordb.pgvector import PgVector
from agno.knowledge.embedder.base import Embedder

from app.config import config
from utils.logger import setup_logger

logger = setup_logger(
    "knowledge_manager",
    level=logging.DEBUG if config.enable_debug_logging else logging.INFO,
)


def _normalize_async_url(raw_url: str) -> str:
    """Convert a Postgres URL to an asyncpg-compatible DSN."""
    url = raw_url.strip()
    if "+asyncpg" in url:
        return url
    if url.startswith("postgresql+psycopg://"):
        return url.replace("postgresql+psycopg://", "postgresql+asyncpg://", 1)
    if url.startswith("postgresql+psycopg2://"):
        return url.replace("postgresql+psycopg2://", "postgresql+asyncpg://", 1)
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+asyncpg://", 1)
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+asyncpg://", 1)
    return url


def _normalize_sync_url(raw_url: str) -> str:
    """Normalize Postgres URLs for synchronous SQLAlchemy engines."""
    url = raw_url.strip()
    if "+psycopg" in url or "+psycopg2" in url:
        return url
    if url.startswith("postgresql+asyncpg://"):
        return url.replace("postgresql+asyncpg://", "postgresql+psycopg://", 1)
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+psycopg://", 1)
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+psycopg://", 1)
    return url


def _first_non_empty(*values: Optional[str]) -> Optional[str]:
    """Return the first non-empty string from the provided values."""
    for value in values:
        if value:
            stripped = value.strip()
            if stripped:
                return stripped
    return None


class KnowledgeManager:
    """Build and cache knowledge-related resources shared across the app."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._async_db: Optional[AsyncPostgresDb] = None
        self._contents_db: Optional[PostgresDb] = None
        self._vector_db: Optional[PgVector] = None
        self._knowledge: Optional[Knowledge] = None
        self._embedder: Optional[Embedder] = None

    def _resolve_embedder_provider(self) -> str:
        provider = (config.knowledge_embedder_provider or "auto").lower()
        if provider != "auto":
            return provider

        model_hint = config.knowledge_embedder_model.lower()
        if model_hint.startswith("gemini"):
            return "google"
        if model_hint.startswith("ollama"):
            return "ollama"

        explicit_api_key = (
            config.knowledge_embedder_api_key
            or os.getenv("KNOWLEDGE_EMBEDDER_API_KEY")
            or os.getenv("OPENAI_API_KEY")
        )
        if explicit_api_key:
            return "openai"
        if config.gemini_api_key or os.getenv("GOOGLE_API_KEY"):
            return "google"
        if os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_HOST"):
            return "ollama"
        return "openai"

    def _build_embedder(self) -> Optional[Embedder]:
        provider = self._resolve_embedder_provider()
        model = config.knowledge_embedder_model

        try:
            if provider == "openai":
                api_key = (
                    config.knowledge_embedder_api_key
                    or os.getenv("KNOWLEDGE_EMBEDDER_API_KEY")
                    or os.getenv("OPENAI_API_KEY")
                )
                if not api_key:
                    logger.warning(
                        "OpenAI embedder selected but no OPENAI_API_KEY provided. "
                        "Falling back to Google Gemini embedder if available."
                    )
                    if config.gemini_api_key or os.getenv("GOOGLE_API_KEY"):
                        provider = "google"
                    else:
                        return None

                if not model:
                    # Allow PgVector to fall back to its default OpenAI embedder.
                    return None

                from agno.knowledge.embedder.openai import OpenAIEmbedder

                embedder_kwargs = {"id": model}
                if config.knowledge_embedder_dimensions:
                    embedder_kwargs["dimensions"] = config.knowledge_embedder_dimensions
                embedder_kwargs["api_key"] = api_key
                if config.knowledge_embedder_base_url:
                    embedder_kwargs["base_url"] = config.knowledge_embedder_base_url
                return OpenAIEmbedder(**embedder_kwargs)

            if provider == "google":
                api_key = (
                    config.knowledge_embedder_api_key
                    or os.getenv("KNOWLEDGE_EMBEDDER_API_KEY")
                    or config.gemini_api_key
                    or os.getenv("GOOGLE_API_KEY")
                )
                if not api_key:
                    logger.warning(
                        "Google embedder selected but no Gemini API key provided. "
                        "Falling back to OpenAI embedder if available."
                    )
                    fallback_api = (
                        os.getenv("OPENAI_API_KEY")
                        or config.knowledge_embedder_api_key
                        or os.getenv("KNOWLEDGE_EMBEDDER_API_KEY")
                    )
                    if fallback_api:
                        from agno.knowledge.embedder.openai import OpenAIEmbedder

                        embedder_kwargs = {"id": model or "text-embedding-3-small"}
                        if config.knowledge_embedder_dimensions:
                            embedder_kwargs["dimensions"] = config.knowledge_embedder_dimensions
                        embedder_kwargs["api_key"] = fallback_api
                        if config.knowledge_embedder_base_url:
                            embedder_kwargs["base_url"] = config.knowledge_embedder_base_url
                        return OpenAIEmbedder(**embedder_kwargs)
                    return None
                from agno.knowledge.embedder.google import GeminiEmbedder

                embedder_kwargs = {"id": model or "models/embedding-001"}
                if config.knowledge_embedder_dimensions:
                    embedder_kwargs["dimensions"] = config.knowledge_embedder_dimensions
                embedder_kwargs["api_key"] = api_key
                if config.knowledge_embedder_base_url:
                    embedder_kwargs["client_params"] = {"api_endpoint": config.knowledge_embedder_base_url}
                return GeminiEmbedder(**embedder_kwargs)

            if provider == "ollama":
                from agno.knowledge.embedder.ollama import OllamaEmbedder

                embedder_kwargs = {"id": model or "nomic-embed-text"}
                if config.knowledge_embedder_dimensions:
                    embedder_kwargs["dimensions"] = config.knowledge_embedder_dimensions
                if config.knowledge_embedder_base_url:
                    embedder_kwargs["base_url"] = config.knowledge_embedder_base_url
                return OllamaEmbedder(**embedder_kwargs)

            logger.warning("Unsupported knowledge embedder provider '%s'.", provider)
        except ImportError as exc:
            logger.warning("Embedder dependencies missing for provider '%s': %s", provider, exc)
        except Exception as exc:  # pragma: no cover
            logger.error("Failed to initialize embedder for provider '%s': %s", provider, exc)
        return None

    @property
    def embedder(self) -> Optional[Embedder]:
        with self._lock:
            if self._embedder is not None:
                return self._embedder

        embedder = self._build_embedder()
        with self._lock:
            self._embedder = embedder
            if embedder is not None:
                logger.info(
                    "Knowledge embedder configured (provider=%s, model=%s).",
                    self._resolve_embedder_provider(),
                    getattr(embedder, "id", None),
                )
        return self._embedder

    @property
    def async_db(self) -> Optional[AsyncPostgresDb]:
        """Return shared AsyncPostgresDb instance (if configured)."""
        with self._lock:
            if self._async_db is not None:
                return self._async_db

            db_url = _first_non_empty(config.agno_db_url, config.database_url)
            if not db_url:
                logger.debug("No database URL provided for AsyncPostgresDb.")
                return None

            normalized = _normalize_async_url(db_url)
            try:
                self._async_db = AsyncPostgresDb(
                    db_url=normalized,
                    db_schema=config.agno_db_schema,
                )
                logger.info("Initialized shared AsyncPostgresDb connection.")
            except ImportError as exc:
                logger.warning(
                    "AsyncPostgresDb unavailable. Install asyncpg/sqlalchemy extras. Reason: %s",
                    exc,
                )
            except Exception as exc:  # pragma: no cover
                logger.error("Failed to initialize AsyncPostgresDb: %s", exc)
            return self._async_db

    @property
    def contents_db(self) -> Optional[PostgresDb]:
        """Return PostgresDb for storing knowledge content metadata."""
        with self._lock:
            if self._contents_db is not None:
                return self._contents_db

            db_url = _first_non_empty(config.agno_db_url, config.database_url)
            if not db_url:
                logger.debug("No database URL provided for PostgresDb.")
                return None

            normalized = _normalize_sync_url(db_url)
            try:
                self._contents_db = PostgresDb(
                    db_url=normalized,
                    db_schema=config.agno_db_schema,
                    knowledge_table="agno_knowledge",
                )
                logger.info("Configured PostgresDb for knowledge contents.")
            except ImportError as exc:
                logger.warning(
                    "PostgresDb unavailable. Install sqlalchemy/psycopg extras. Reason: %s",
                    exc,
                )
            except Exception as exc:  # pragma: no cover
                logger.error("Failed to initialize PostgresDb: %s", exc)
            return self._contents_db

    @property
    def vector_db(self) -> Optional[PgVector]:
        """Return pgvector-backed vector store."""
        with self._lock:
            if self._vector_db is not None:
                return self._vector_db

            db_url = _first_non_empty(
                config.agno_pgvector_db_url, config.agno_db_url, config.database_url
            )
            if not db_url:
                logger.debug("No database URL provided for PgVector.")
                return None

            normalized = _normalize_sync_url(db_url)
            try:
                self._vector_db = PgVector(
                    table_name=config.agno_pgvector_table,
                    schema=config.agno_pgvector_schema,
                    db_url=normalized,
                    embedder=self.embedder,
                )
                logger.info(
                    "Configured PgVector store at %s.%s",
                    config.agno_pgvector_schema,
                    config.agno_pgvector_table,
                )
            except ImportError as exc:
                logger.warning(
                    "PgVector support unavailable. Install pgvector/sqlalchemy extras. Reason: %s",
                    exc,
                )
            except Exception as exc:  # pragma: no cover
                logger.error("Failed to initialize PgVector: %s", exc)
            return self._vector_db

    @property
    def knowledge(self) -> Optional[Knowledge]:
        """Return shared Knowledge instance backed by pgvector."""
        with self._lock:
            if self._knowledge is not None:
                return self._knowledge

            vector_db = self.vector_db
            if vector_db is None:
                logger.debug("Knowledge base skipped because vector DB is unavailable.")
                return None

            contents_db = self.contents_db
            try:
                self._knowledge = Knowledge(
                    name="agent_pgvector_knowledge",
                    description="Persistent research knowledge stored in pgvector.",
                    vector_db=vector_db,
                    contents_db=contents_db,
                )
                logger.info("Knowledge base initialized.")
            except Exception as exc:  # pragma: no cover
                logger.error("Failed to initialize Knowledge: %s", exc)
            return self._knowledge

    def reset(self) -> None:
        """Reset cached resources. Useful for tests."""
        with self._lock:
            self._knowledge = None
            self._vector_db = None
            self._contents_db = None
            self._async_db = None
            self._embedder = None


@lru_cache(maxsize=1)
def get_knowledge_manager() -> KnowledgeManager:
    """Return the singleton KnowledgeManager instance."""
    return KnowledgeManager()


__all__ = ["KnowledgeManager", "get_knowledge_manager"]
