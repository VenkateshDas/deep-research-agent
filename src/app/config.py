"""Configuration for the application."""
import os
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import List

load_dotenv()


class Config(BaseModel):
    """Application configuration."""
    
    # Model provider
    model_provider: str = os.getenv("MODEL_PROVIDER", "openrouter").strip().lower()
    
    # OpenRouter
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "")
    openrouter_base_url: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    
    # Google Gemini
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_base_url: str = os.getenv(
        "GEMINI_BASE_URL",
        "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    
    # SearXNG
    searxng_url: str = os.getenv("SEARXNG_URL", "http://localhost:8080")
    
    # Agent settings
    max_search_results: int = int(os.getenv("MAX_SEARCH_RESULTS", "5"))  # Reduced to prevent context overflow
    max_concurrent_scrapes: int = int(os.getenv("MAX_CONCURRENT_SCRAPES", "5"))
    search_depth: int = int(os.getenv("SEARCH_DEPTH", "1"))  # Reduced to limit number of searches

    # Database configuration
    database_url: str = os.getenv("DATABASE_URL", "").strip()
    agno_db_url: str = os.getenv("AGNO_DB_URL", "").strip()
    agno_db_schema: str = (os.getenv("AGNO_DB_SCHEMA", "ai") or "ai").strip()
    agno_pgvector_db_url: str = os.getenv("AGNO_PGVECTOR_DB_URL", "").strip()
    agno_pgvector_schema: str = (os.getenv("AGNO_PGVECTOR_SCHEMA", "") or "").strip()
    agno_pgvector_table: str = (
        os.getenv("AGNO_PGVECTOR_TABLE", "agent_knowledge") or "agent_knowledge"
    ).strip()

    # Knowledge ingestion & chunking
    knowledge_chunk_strategy: str = (
        os.getenv("KNOWLEDGE_CHUNK_STRATEGY", "semantic") or "semantic"
    ).strip().lower()
    knowledge_chunk_size: int = int(os.getenv("KNOWLEDGE_CHUNK_SIZE", "1600"))
    knowledge_chunk_overlap: int = int(os.getenv("KNOWLEDGE_CHUNK_OVERLAP", "200"))
    knowledge_max_file_size_mb: int = int(os.getenv("KNOWLEDGE_MAX_FILE_SIZE_MB", "25"))
    knowledge_allowed_file_types: str = (
        os.getenv(
            "KNOWLEDGE_ALLOWED_FILE_TYPES",
            "pdf,doc,docx,txt,md,markdown,png,jpg,jpeg,gif,xls,xlsx",
        )
        or ""
    ).lower()
    knowledge_allowed_extensions: List[str] = []

    # Embedder configuration
    knowledge_embedder_provider: str = (
        os.getenv("KNOWLEDGE_EMBEDDER_PROVIDER", "auto") or "auto"
    ).strip().lower()
    knowledge_embedder_model: str = os.getenv("KNOWLEDGE_EMBEDDER_MODEL", "").strip()
    knowledge_embedder_dimensions: int = int(os.getenv("KNOWLEDGE_EMBEDDER_DIMENSIONS", "0"))
    knowledge_embedder_api_key: str = os.getenv("KNOWLEDGE_EMBEDDER_API_KEY", "").strip()
    knowledge_embedder_base_url: str = os.getenv("KNOWLEDGE_EMBEDDER_BASE_URL", "").strip()
    
    # Logging
    enable_debug_logging: bool = os.getenv("ENABLE_DEBUG_LOGGING", "false").lower() == "true"
    
    def validate(self):
        """Validate required configuration."""
        allowed_providers = {"openrouter", "gemini"}
        if self.model_provider not in allowed_providers:
            raise ValueError(f"MODEL_PROVIDER must be one of {allowed_providers}")

        if self.model_provider == "openrouter":
            if not self.openrouter_api_key:
                raise ValueError("OPENROUTER_API_KEY is required for OpenRouter provider")
        elif self.model_provider == "gemini":
            if not self.gemini_api_key:
                raise ValueError("GEMINI_API_KEY is required for Gemini provider")
            # Agno expects GOOGLE_API_KEY for Gemini authentication
            os.environ.setdefault("GOOGLE_API_KEY", self.gemini_api_key)

        if not self.searxng_url:
            raise ValueError("SEARXNG_URL is required")

        # Normalize database settings with sensible fallbacks
        self.agno_db_schema = (self.agno_db_schema or "ai").strip() or "ai"
        self.agno_pgvector_schema = (
            (self.agno_pgvector_schema or self.agno_db_schema).strip() or self.agno_db_schema
        )
        self.agno_pgvector_table = (
            (self.agno_pgvector_table or "agent_knowledge").strip() or "agent_knowledge"
        )

        if not self.agno_db_url and self.database_url:
            self.agno_db_url = self.database_url.strip()
        if not self.agno_pgvector_db_url and self.database_url:
            self.agno_pgvector_db_url = self.database_url.strip()

        allowed_chunk_strategies = {
            "document",
            "semantic",
            "fixed",
            "agentic",
            "recursive",
        }
        if self.knowledge_chunk_strategy not in allowed_chunk_strategies:
            raise ValueError(
                f"KNOWLEDGE_CHUNK_STRATEGY must be one of {allowed_chunk_strategies}"
            )
        if self.knowledge_chunk_size <= 0:
            raise ValueError("KNOWLEDGE_CHUNK_SIZE must be greater than zero")
        if self.knowledge_chunk_overlap < 0:
            raise ValueError("KNOWLEDGE_CHUNK_OVERLAP cannot be negative")
        if self.knowledge_max_file_size_mb <= 0:
            raise ValueError("KNOWLEDGE_MAX_FILE_SIZE_MB must be greater than zero")
        if self.knowledge_embedder_dimensions < 0:
            raise ValueError("KNOWLEDGE_EMBEDDER_DIMENSIONS cannot be negative")

        allowed_providers = {"openai", "google", "ollama", "auto"}
        if self.knowledge_embedder_provider not in allowed_providers:
            raise ValueError(
                f"KNOWLEDGE_EMBEDDER_PROVIDER must be one of {allowed_providers}"
            )

        raw_types = [ext.strip().lstrip(".") for ext in self.knowledge_allowed_file_types.split(",")]
        normalized_types = [ext.lower() for ext in raw_types if ext]
        if not normalized_types:
            normalized_types = ["pdf", "doc", "docx", "txt", "md", "markdown", "png", "jpg", "jpeg", "gif", "xlsx"]
        self.knowledge_allowed_extensions = normalized_types


config = Config()
config.validate()
