"""Centralized utilities for managing the Agno knowledge base and vector store."""

from __future__ import annotations

import threading
import logging
from functools import lru_cache
from typing import Optional
from enum import Enum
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
        provider_setting = config.knowledge_embedder_provider or "auto"

        # Handle different provider types properly
        if isinstance(provider_setting, str):
            provider = provider_setting.strip().lower()
        elif hasattr(provider_setting, 'value'):  # It's an Enum
            provider = provider_setting.value.lower()
        else:
            provider = str(provider_setting).strip().lower()

        if not provider or provider == "auto":
            # Auto-detect provider based on available API keys and model hints
            model_hint = config.knowledge_embedder_model.lower() if config.knowledge_embedder_model else ""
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
        
        return provider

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

            # For local development, if no AGNO_DB_URL is set, use the default DATABASE_URL
            # but warn if it points to localhost (suggesting Docker should be running)
            if "localhost" in db_url and "AGNO_DB_URL" not in os.environ:
                logger.warning(
                    "DATABASE_URL points to localhost. "
                    "Consider running 'docker-compose up' to start the database, "
                    "or set AGNO_DB_URL to use a different database."
                )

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
                logger.warning("Failed to initialize AsyncPostgresDb: %s", exc)
                logger.info("Knowledge base will operate in memory-only mode.")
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

            # For local development, if no AGNO_DB_URL is set, use the default DATABASE_URL
            # but warn if it points to localhost (suggesting Docker should be running)
            if "localhost" in db_url and "AGNO_DB_URL" not in os.environ:
                logger.warning(
                    "DATABASE_URL points to localhost. "
                    "Consider running 'docker-compose up' to start the database, "
                    "or set AGNO_DB_URL to use a different database."
                )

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
                logger.warning("Failed to initialize PostgresDb: %s", exc)
                logger.info("Knowledge base will operate in memory-only mode.")
            return self._contents_db

    @property
    def vector_db(self) -> Optional[PgVector]:
        """Return pgvector-backed vector store with hybrid search support."""
        with self._lock:
            if self._vector_db is not None:
                return self._vector_db

            db_url = _first_non_empty(
                config.agno_pgvector_db_url, config.agno_db_url, config.database_url
            )
            if not db_url:
                logger.debug("No database URL provided for PgVector.")
                return None

            # Check if embedder is available
            embedder = self.embedder
            if embedder is None:
                logger.error("Embedder not available; cannot initialize PgVector.")
                return None

            normalized = _normalize_sync_url(db_url)
            try:
                # Try to import SearchType for hybrid search support
                pgvector_kwargs = {
                    "table_name": config.agno_pgvector_table,
                    "schema": config.agno_pgvector_schema,
                    "db_url": normalized,
                    "embedder": embedder,
                }
                
                # Add search_type if hybrid search is enabled and supported
                if config.knowledge_use_hybrid_search:
                    try:
                        from agno.vectordb.pgvector import SearchType
                        pgvector_kwargs["search_type"] = SearchType.hybrid
                        logger.info("Hybrid search enabled (semantic + keyword)")
                    except (ImportError, AttributeError):
                        logger.warning(
                            "SearchType.hybrid not available in this Agno version. "
                            "Using default vector search. Consider upgrading Agno."
                        )
                
                self._vector_db = PgVector(**pgvector_kwargs)
                
                search_mode = "hybrid" if config.knowledge_use_hybrid_search else "vector"
                logger.info(
                    "Configured PgVector store at %s.%s (search=%s, reranking=%s)",
                    config.agno_pgvector_schema,
                    config.agno_pgvector_table,
                    search_mode,
                    config.knowledge_use_reranking,
                )
            except ImportError as exc:
                logger.error(
                    "PgVector support unavailable. Install pgvector/sqlalchemy extras. Reason: %s",
                    exc,
                    exc_info=True,
                )
            except Exception as exc:  # pragma: no cover
                logger.error("Failed to initialize PgVector: %s", exc, exc_info=True)
            return self._vector_db

    @property
    def knowledge(self) -> Optional[Knowledge]:
        """Return shared Knowledge instance backed by pgvector with reranking support."""
        with self._lock:
            if self._knowledge is not None:
                return self._knowledge

            vector_db = self.vector_db
            if vector_db is None:
                logger.debug("Knowledge base skipped because vector DB is unavailable.")
                logger.info("Knowledge base will operate in memory-only mode.")
                return None

            contents_db = self.contents_db
            
            # Configure reranker if enabled
            reranker = None
            if config.knowledge_use_reranking:
                reranker = self._build_reranker()
            
            try:
                knowledge_kwargs = {
                    "name": "agent_pgvector_knowledge",
                    "description": "Persistent research knowledge stored in pgvector with enhanced RAG.",
                    "vector_db": vector_db,
                    "contents_db": contents_db,
                    "max_results": config.knowledge_initial_k,
                }
                
                # Add reranker if available (note: reranker is not a standard Knowledge parameter)
                # It may need to be configured differently depending on Agno version
                if reranker:
                    try:
                        knowledge_kwargs["reranker"] = reranker
                    except TypeError:
                        logger.warning("Reranker parameter not supported in this Agno version")
                
                self._knowledge = Knowledge(**knowledge_kwargs)
                logger.info(
                    "Knowledge base initialized (max_results=%d, reranker=%s)",
                    config.knowledge_initial_k,
                    "enabled" if reranker else "disabled",
                )
            except Exception as exc:  # pragma: no cover
                logger.error("Failed to initialize Knowledge: %s", exc, exc_info=True)
                logger.info("Knowledge base will operate in memory-only mode.")
            return self._knowledge
    
    def _build_reranker(self):
        """Build reranker based on configuration using OpenAI."""
        from app.config import RerankerType
        
        reranker_type = config.knowledge_reranker_type
        
        try:
            if reranker_type == RerankerType.LLM:
                # Use OpenAI for LLM-based reranking
                api_key = config.knowledge_embedder_api_key or config.openai_api_key or os.getenv("OPENAI_API_KEY")
                if not api_key:
                    logger.warning("OpenAI API key not provided, reranking disabled")
                    return None
                
                try:
                    from agno.knowledge.reranker import OpenAIReranker
                except ImportError:
                    logger.warning(
                        "OpenAIReranker not available in this Agno version. "
                        "Reranking disabled. Consider upgrading Agno or disabling reranking."
                    )
                    return None
                
                # Use configured model or default to gpt-4o-mini for cost-effectiveness
                reranker_model = config.knowledge_reranker_model or "gpt-4o-mini"
                
                logger.info(f"Initializing OpenAI reranker with model: {reranker_model}")
                return OpenAIReranker(
                    model=reranker_model,
                    api_key=api_key,
                )
            
            elif reranker_type == RerankerType.CROSS_ENCODER:
                # Cross-encoder reranking using OpenAI embeddings similarity
                logger.info("Cross-encoder mode: Agno will use embedder for reranking automatically")
                # Return None - Agno will use the embedder for reranking
                return None
            
            elif reranker_type == RerankerType.MULTI_STAGE:
                # Multi-stage reranking: embeddings first, then LLM
                logger.warning("Multi-stage reranking not yet fully implemented, using LLM reranking")
                return self._build_reranker_llm()
            
            else:
                # RerankerType.NONE or unknown
                logger.info("Reranking disabled")
                return None
                
        except ImportError as exc:
            logger.warning("Reranker dependencies missing: %s. Reranking disabled.", exc)
            return None
        except Exception as exc:
            logger.warning("Failed to initialize reranker: %s. Reranking disabled.", exc)
            return None
    
    def _build_reranker_llm(self):
        """Build OpenAI LLM reranker (helper method)."""
        api_key = config.knowledge_embedder_api_key or config.openai_api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            logger.warning("No OpenAI API key available for LLM reranker")
            return None
        
        try:
            from agno.knowledge.reranker import OpenAIReranker
        except ImportError:
            logger.warning("OpenAIReranker not available in this Agno version")
            return None
        
        try:
            reranker_model = config.knowledge_reranker_model or "gpt-4o-mini"
            return OpenAIReranker(model=reranker_model, api_key=api_key)
        except Exception as exc:
            logger.warning("Failed to build LLM reranker: %s", exc)
            return None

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
