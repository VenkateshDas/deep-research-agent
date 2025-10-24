"""Configuration for the application."""
import os
from dotenv import load_dotenv
from pydantic import BaseModel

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


config = Config()
config.validate()
