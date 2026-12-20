"""Enhanced configuration system with improved validation and error handling."""
import os
from typing import Dict, Any, List, Optional, Union
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum
from dotenv import load_dotenv

load_dotenv()


class LogLevel(Enum):
    """Log levels enumeration."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class ModelProvider(Enum):
    """Model provider enumeration."""
    OPENROUTER = "openrouter"
    GEMINI = "gemini"
    OPENAI = "openai"


class ChunkStrategy(Enum):
    """Chunking strategy enumeration."""
    AUTO = "auto"
    DOCUMENT = "document"
    SEMANTIC = "semantic"
    FIXED = "fixed"
    AGENTIC = "agentic"
    RECURSIVE = "recursive"
    HYBRID = "hybrid"


class EmbedderProvider(Enum):
    """Embedder provider enumeration."""
    OPENAI = "openai"
    GOOGLE = "google"
    OLLAMA = "ollama"
    AUTO = "auto"


class RetrievalProfile(Enum):
    """Retrieval profile enumeration for different speed/quality tradeoffs."""
    FAST = "fast"
    BALANCED = "balanced"
    QUALITY = "quality"


class RerankerType(Enum):
    """Reranker type enumeration."""
    NONE = "none"
    CROSS_ENCODER = "cross_encoder"
    LLM = "llm"
    MULTI_STAGE = "multi_stage"


@dataclass
class ConfigurationError(Exception):
    """Custom configuration error with detailed context."""
    message: str
    field_name: str = ""
    field_value: Any = None
    allowed_values: List[str] = field(default_factory=list)
    
    def __str__(self) -> str:
        if self.field_name and self.allowed_values:
            return f"{self.message} Field: '{self.field_name}'. Allowed values: {self.allowed_values}. Current value: {self.field_value}"
        return self.message


class EnhancedConfig:
    """Enhanced configuration with improved validation and error handling."""
    
    def __init__(self, profile: str = "development"):
        """
        Initialize enhanced configuration.
        
        Args:
            profile: Configuration profile (development, testing, production)
        """
        self.profile = profile
        self._config = {}
        self._load_from_environment()
        self._validate_configuration()
        self._normalize_configuration()
    
    def _load_from_environment(self) -> None:
        """Load configuration from environment variables."""
        # Model Provider Configuration
        self.model_provider = self._get_env_enum("MODEL_PROVIDER", ModelProvider, ModelProvider.OPENROUTER)
        self.openrouter_api_key = self._get_env_str("OPENROUTER_API_KEY", required=False)
        self.openrouter_base_url = self._get_env_str("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        self.gemini_api_key = self._get_env_str("GEMINI_API_KEY", required=False)
        self.gemini_base_url = self._get_env_str(
            "GEMINI_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai/"
        )
        self.openai_api_key = self._get_env_str("OPENAI_API_KEY", required=False)
        self.openai_base_url = self._get_env_str("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.model_temperature = self._get_env_float("MODEL_TEMPERATURE", 0.7, min_value=0.0, max_value=2.0)
        self.model_max_tokens = self._get_env_int("MODEL_MAX_TOKENS", 4096, min_value=1, max_value=32768)
        
        # SearXNG Configuration
        self.searxng_url = self._get_env_str("SEARXNG_URL", "http://localhost:8080", required=True)
        
        # Agent Settings
        self.max_search_results = self._get_env_int("MAX_SEARCH_RESULTS", 5, min_value=1, max_value=20)
        self.max_concurrent_scrapes = self._get_env_int("MAX_CONCURRENT_SCRAPES", 10, min_value=1, max_value=50)
        self.search_depth = self._get_env_int("SEARCH_DEPTH", 1, min_value=1, max_value=5)
        self.agent_timeout_seconds = self._get_env_int("AGENT_TIMEOUT_SECONDS", 300, min_value=30, max_value=3600)

        # Performance Optimization Settings
        self.enable_query_refinement = self._get_env_bool("ENABLE_QUERY_REFINEMENT", True)
        self.query_refinement_timeout = self._get_env_int("QUERY_REFINEMENT_TIMEOUT", 5, min_value=1, max_value=30)
        self.openrouter_use_nitro = self._get_env_bool("OPENROUTER_USE_NITRO", True)
        self.dynamic_tool_limits = self._get_env_bool("DYNAMIC_TOOL_LIMITS", True)
        self.lazy_load_knowledge_base = self._get_env_bool("LAZY_LOAD_KNOWLEDGE_BASE", True)

        # Team Settings (see https://docs.agno.com/concepts/teams/overview)
        self.enable_research_team = self._get_env_bool("ENABLE_RESEARCH_TEAM", True)
        self.research_team_share_interactions = self._get_env_bool(
            "RESEARCH_TEAM_SHARE_INTERACTIONS", True
        )
        self.research_team_delegate_all = self._get_env_bool("RESEARCH_TEAM_DELEGATE_ALL", False)
        
        # Database Configuration
        self.database_url = self._get_env_str("DATABASE_URL", required=False)
        self.agno_db_url = self._get_env_str("AGNO_DB_URL", required=False)
        self.agno_db_schema = self._get_env_str("AGNO_DB_SCHEMA", "ai")
        self.agno_pgvector_db_url = self._get_env_str("AGNO_PGVECTOR_DB_URL", required=False)
        self.agno_pgvector_schema = self._get_env_str("AGNO_PGVECTOR_SCHEMA", self.agno_db_schema)
        self.agno_pgvector_table = self._get_env_str("AGNO_PGVECTOR_TABLE", "agent_knowledge")
        
        # Knowledge Ingestion & Chunking
        self.knowledge_chunk_strategy = self._get_env_enum(
            "KNOWLEDGE_CHUNK_STRATEGY",
            ChunkStrategy,
            ChunkStrategy.AUTO
        )
        self.knowledge_chunk_size = self._get_env_int("KNOWLEDGE_CHUNK_SIZE", 1000, min_value=100, max_value=8000)
        self.knowledge_chunk_overlap = self._get_env_int("KNOWLEDGE_CHUNK_OVERLAP", 150, min_value=0, max_value=2000)
        self.knowledge_semantic_threshold = self._get_env_float("KNOWLEDGE_SEMANTIC_THRESHOLD", 0.65, min_value=0.0, max_value=1.0)
        self.knowledge_use_hierarchical = self._get_env_bool("KNOWLEDGE_USE_HIERARCHICAL", True)
        self.knowledge_max_file_size_mb = self._get_env_int("KNOWLEDGE_MAX_FILE_SIZE_MB", 25, min_value=1, max_value=100)
        self.knowledge_allowed_file_types = self._get_env_str(
            "KNOWLEDGE_ALLOWED_FILE_TYPES",
            "pdf,doc,docx,txt,md,markdown,png,jpg,jpeg,gif,xls,xlsx"
        )
        
        # Retrieval Configuration
        self.knowledge_retrieval_profile = self._get_env_enum(
            "KNOWLEDGE_RETRIEVAL_PROFILE",
            RetrievalProfile,
            RetrievalProfile.BALANCED
        )
        self.knowledge_initial_k = self._get_env_int("KNOWLEDGE_INITIAL_K", 20, min_value=1, max_value=100)
        self.knowledge_rerank_k = self._get_env_int("KNOWLEDGE_RERANK_K", 10, min_value=1, max_value=50)
        self.knowledge_similarity_threshold = self._get_env_float("KNOWLEDGE_SIMILARITY_THRESHOLD", 0.70, min_value=0.0, max_value=1.0)
        self.knowledge_use_hybrid_search = self._get_env_bool("KNOWLEDGE_USE_HYBRID_SEARCH", True)
        
        # Reranking Configuration
        self.knowledge_use_reranking = self._get_env_bool("KNOWLEDGE_USE_RERANKING", True)
        self.knowledge_reranker_type = self._get_env_enum(
            "KNOWLEDGE_RERANKER_TYPE",
            RerankerType,
            RerankerType.LLM
        )
        self.knowledge_reranker_model = self._get_env_str("KNOWLEDGE_RERANKER_MODEL", "gpt-4o-mini")
        
        # Query Enhancement
        self.knowledge_use_query_expansion = self._get_env_bool("KNOWLEDGE_USE_QUERY_EXPANSION", True)
        self.knowledge_use_multi_query = self._get_env_bool("KNOWLEDGE_USE_MULTI_QUERY", False)
        self.knowledge_max_query_variants = self._get_env_int("KNOWLEDGE_MAX_QUERY_VARIANTS", 3, min_value=1, max_value=10)
        
        # Evaluation & Monitoring
        self.knowledge_enable_metrics = self._get_env_bool("KNOWLEDGE_ENABLE_METRICS", True)
        self.knowledge_log_retrievals = self._get_env_bool("KNOWLEDGE_LOG_RETRIEVALS", True)
        
        # Embedder Configuration
        self.knowledge_embedder_provider = self._get_env_enum(
            "KNOWLEDGE_EMBEDDER_PROVIDER",
            EmbedderProvider,
            EmbedderProvider.AUTO
        )
        self.knowledge_embedder_model = self._get_env_str("KNOWLEDGE_EMBEDDER_MODEL", required=False)
        self.knowledge_embedder_dimensions = self._get_env_int("KNOWLEDGE_EMBEDDER_DIMENSIONS", 0, min_value=0, max_value=8192)
        self.knowledge_embedder_api_key = self._get_env_str("KNOWLEDGE_EMBEDDER_API_KEY", required=False)
        self.knowledge_embedder_base_url = self._get_env_str("KNOWLEDGE_EMBEDDER_BASE_URL", required=False)
        
        # Performance & Security Settings
        self.connection_pool_size = self._get_env_int("CONNECTION_POOL_SIZE", 10, min_value=1, max_value=50)
        self.request_timeout_seconds = self._get_env_int("REQUEST_TIMEOUT", 30, min_value=5, max_value=120)
        self.enable_caching = self._get_env_bool("ENABLE_CACHING", True)
        self.cache_ttl_seconds = self._get_env_int("CACHE_TTL_SECONDS", 3600, min_value=60, max_value=86400)
        self.enable_semantic_ranking = self._get_env_bool("ENABLE_SEMANTIC_RANKING", False)
        
        # Logging Configuration
        self.log_level = self._get_env_enum("LOG_LEVEL", LogLevel, LogLevel.INFO)
        self.enable_debug_logging = self._get_env_bool("ENABLE_DEBUG_LOGGING", False)
        self.log_file_enabled = self._get_env_bool("LOG_FILE_ENABLED", True)
        self.log_file_path = self._get_env_str("LOG_FILE_PATH", "logs")
        
        # Semantic Ranking Settings
        self.semantic_ranking_threshold = self._get_env_float("SEMANTIC_RANKING_THRESHOLD", 0.5, min_value=0.0, max_value=1.0)
        self.embedding_batch_size = self._get_env_int("EMBEDDING_BATCH_SIZE", 10, min_value=1, max_value=100)
        
        # MCP Settings
        self.enable_mcp = self._get_env_bool("ENABLE_MCP", True)
        self.mcp_timeout_seconds = self._get_env_int("MCP_TIMEOUT_SECONDS", 30, min_value=10, max_value=300)
        
        # Performance Monitoring
        self.enable_performance_monitoring = self._get_env_bool("ENABLE_PERFORMANCE_MONITORING", True)
        self.health_check_interval = self._get_env_int("HEALTH_CHECK_INTERVAL", 30, min_value=10, max_value=3600)
        
        # Extract file extensions list
        self.knowledge_allowed_extensions = self._extract_file_extensions()
    
    def _get_env_str(self, key: str, default: str = "", required: bool = False) -> str:
        """Get string configuration from environment variable."""
        value = os.getenv(key, default).strip()
        if required and not value:
            raise ConfigurationError(f"Required environment variable {key} is not set", key, value)
        return value
    
    def _get_env_int(self, key: str, default: int, min_value: Optional[int] = None, max_value: Optional[int] = None) -> int:
        """Get integer configuration from environment variable."""
        env_value = os.getenv(key)
        if env_value is None:
            return default
        
        try:
            value = int(env_value)
            if min_value is not None and value < min_value:
                raise ConfigurationError(
                    f"Value {value} for {key} is below minimum {min_value}",
                    key, value, [str(min_value), str(max_value)] if max_value else [str(min_value)]
                )
            if max_value is not None and value > max_value:
                raise ConfigurationError(
                    f"Value {value} for {key} is above maximum {max_value}",
                    key, value, [str(min_value), str(max_value)] if min_value else [str(max_value)]
                )
            return value
        except ValueError:
            raise ConfigurationError(f"Invalid integer value for {key}: {env_value}", key, env_value)
    
    def _get_env_float(self, key: str, default: float, min_value: Optional[float] = None, max_value: Optional[float] = None) -> float:
        """Get float configuration from environment variable."""
        env_value = os.getenv(key)
        if env_value is None:
            return default
        
        try:
            value = float(env_value)
            if min_value is not None and value < min_value:
                raise ConfigurationError(
                    f"Value {value} for {key} is below minimum {min_value}",
                    key, value, [str(min_value), str(max_value)] if max_value else [str(min_value)]
                )
            if max_value is not None and value > max_value:
                raise ConfigurationError(
                    f"Value {value} for {key} is above maximum {max_value}",
                    key, value, [str(min_value), str(max_value)] if min_value else [str(max_value)]
                )
            return value
        except ValueError:
            raise ConfigurationError(f"Invalid float value for {key}: {env_value}", key, env_value)
    
    def _get_env_bool(self, key: str, default: bool) -> bool:
        """Get boolean configuration from environment variable."""
        env_value = os.getenv(key)
        if env_value is None:
            return default
        
        return env_value.lower() in ("true", "1", "yes", "on")
    
    def _get_env_enum(self, key: str, enum_class: type, default) -> Enum:
        """Get enum configuration from environment variable."""
        env_value = os.getenv(key)
        if env_value is None:
            return default
        
        try:
            return enum_class(env_value.lower())
        except ValueError:
            allowed_values = [e.value for e in enum_class]
            raise ConfigurationError(
                f"Invalid value for {key}: {env_value}",
                key, env_value, allowed_values
            )
    
    def _extract_file_extensions(self) -> List[str]:
        """Extract file extensions from configuration."""
        raw_types = [ext.strip().lstrip(".") for ext in self.knowledge_allowed_file_types.split(",")]
        return [ext.lower() for ext in raw_types if ext]
    
    def _validate_configuration(self) -> None:
        """Validate configuration consistency and dependencies."""
        # Validate model provider and API key compatibility
        if self.model_provider == ModelProvider.OPENROUTER:
            if not self.openrouter_api_key:
                raise ConfigurationError(
                    "OpenRouter API key is required when using OpenRouter provider",
                    "openrouter_api_key"
                )
        elif self.model_provider == ModelProvider.GEMINI:
            if not self.gemini_api_key:
                raise ConfigurationError(
                    "Gemini API key is required when using Gemini provider",
                    "gemini_api_key"
                )
            # Set Google API key for downstream libraries
            os.environ.setdefault("GOOGLE_API_KEY", self.gemini_api_key)
        elif self.model_provider == ModelProvider.OPENAI:
            if not self.openai_api_key:
                raise ConfigurationError(
                    "OpenAI API key is required when using OpenAI provider",
                    "openai_api_key"
                )
        
        # Validate chunking parameters
        if self.knowledge_chunk_overlap >= self.knowledge_chunk_size:
            raise ConfigurationError(
                f"Chunk overlap ({self.knowledge_chunk_overlap}) must be less than chunk size ({self.knowledge_chunk_size})",
                "knowledge_chunk_overlap",
                self.knowledge_chunk_overlap,
                [f"<{self.knowledge_chunk_size}"]
            )
        
        # Validate embedder configuration
        if self.knowledge_embedder_provider == EmbedderProvider.OPENAI:
            if not (self.knowledge_embedder_api_key or os.getenv("OPENAI_API_KEY")):
                raise ConfigurationError(
                    "OpenAI API key is required when using OpenAI embedder",
                    "knowledge_embedder_api_key"
                )
        elif self.knowledge_embedder_provider == EmbedderProvider.GOOGLE:
            if not (self.knowledge_embedder_api_key or os.getenv("GOOGLE_API_KEY")):
                raise ConfigurationError(
                    "Google API key is required when using Google embedder",
                    "knowledge_embedder_api_key"
                )
        
        # Validate database consistency
        if self.agno_pgvector_schema != self.agno_db_schema:
            # Ensure pgvector schema defaults to main schema if not explicitly set
            if not os.getenv("AGNO_PGVECTOR_SCHEMA"):
                self.agno_pgvector_schema = self.agno_db_schema
    
    def _normalize_configuration(self) -> None:
        """Normalize and finalize configuration values."""
        # Ensure database URLs fall back to main database URL if not provided
        if not self.agno_db_url and self.database_url:
            self.agno_db_url = self.database_url
        if not self.agno_pgvector_db_url and (self.agno_db_url or self.database_url):
            self.agno_pgvector_db_url = self.agno_db_url or self.database_url
        
        # Normalize log level based on debug setting
        if self.enable_debug_logging:
            self.log_level = LogLevel.DEBUG
        
        # Ensure log file path directory exists
        if self.log_file_enabled:
            log_path = Path(self.log_file_path)
            log_path.mkdir(parents=True, exist_ok=True)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary (excluding sensitive values)."""
        return {
            "profile": self.profile,
            "model_provider": self.model_provider.value,
            "openrouter_base_url": self.openrouter_base_url,
            "gemini_base_url": self.gemini_base_url,
            "openai_base_url": self.openai_base_url,
            "model_temperature": self.model_temperature,
            "model_max_tokens": self.model_max_tokens,
            "searxng_url": self.searxng_url,
            "max_search_results": self.max_search_results,
            "max_concurrent_scrapes": self.max_concurrent_scrapes,
            "search_depth": self.search_depth,
            "agent_timeout_seconds": self.agent_timeout_seconds,
            "agno_db_schema": self.agno_db_schema,
            "agno_pgvector_schema": self.agno_pgvector_schema,
            "agno_pgvector_table": self.agno_pgvector_table,
            "knowledge_chunk_strategy": self.knowledge_chunk_strategy.value,
            "knowledge_chunk_size": self.knowledge_chunk_size,
            "knowledge_chunk_overlap": self.knowledge_chunk_overlap,
            "knowledge_semantic_threshold": self.knowledge_semantic_threshold,
            "knowledge_use_hierarchical": self.knowledge_use_hierarchical,
            "knowledge_max_file_size_mb": self.knowledge_max_file_size_mb,
            "knowledge_retrieval_profile": self.knowledge_retrieval_profile.value,
            "knowledge_initial_k": self.knowledge_initial_k,
            "knowledge_rerank_k": self.knowledge_rerank_k,
            "knowledge_similarity_threshold": self.knowledge_similarity_threshold,
            "knowledge_use_hybrid_search": self.knowledge_use_hybrid_search,
            "knowledge_use_reranking": self.knowledge_use_reranking,
            "knowledge_reranker_type": self.knowledge_reranker_type.value,
            "knowledge_reranker_model": self.knowledge_reranker_model,
            "knowledge_use_query_expansion": self.knowledge_use_query_expansion,
            "knowledge_use_multi_query": self.knowledge_use_multi_query,
            "knowledge_max_query_variants": self.knowledge_max_query_variants,
            "knowledge_enable_metrics": self.knowledge_enable_metrics,
            "knowledge_log_retrievals": self.knowledge_log_retrievals,
            "knowledge_embedder_provider": self.knowledge_embedder_provider.value,
            "knowledge_embedder_model": self.knowledge_embedder_model,
            "knowledge_embedder_dimensions": self.knowledge_embedder_dimensions,
            "knowledge_embedder_base_url": self.knowledge_embedder_base_url,
            "connection_pool_size": self.connection_pool_size,
            "request_timeout_seconds": self.request_timeout_seconds,
            "enable_caching": self.enable_caching,
            "cache_ttl_seconds": self.cache_ttl_seconds,
            "enable_semantic_ranking": self.enable_semantic_ranking,
            "log_level": self.log_level.value,
            "log_file_enabled": self.log_file_enabled,
            "log_file_path": self.log_file_path,
            "enable_debug_logging": self.enable_debug_logging,
            "semantic_ranking_threshold": self.semantic_ranking_threshold,
            "embedding_batch_size": self.embedding_batch_size,
            "enable_mcp": self.enable_mcp,
            "mcp_timeout_seconds": self.mcp_timeout_seconds,
            "enable_performance_monitoring": self.enable_performance_monitoring,
            "health_check_interval": self.health_check_interval,
            "knowledge_allowed_extensions": self.knowledge_allowed_extensions,
            "enable_research_team": self.enable_research_team,
            "research_team_share_interactions": self.research_team_share_interactions,
            "research_team_delegate_all": self.research_team_delegate_all,
            # Note: API keys are intentionally excluded for security
        }
    
    def get_database_url(self, db_type: str = "main") -> Optional[str]:
        """Get database URL for specific database type."""
        if db_type == "main":
            return self.database_url
        elif db_type == "agno":
            return self.agno_db_url
        elif db_type == "pgvector":
            return self.agno_pgvector_db_url
        else:
            return None
    
    def is_development_mode(self) -> bool:
        """Check if running in development mode."""
        return self.profile == "development"
    
    def is_production_mode(self) -> bool:
        """Check if running in production mode."""
        return self.profile == "production"
    
    def is_testing_mode(self) -> bool:
        """Check if running in testing mode."""
        return self.profile == "testing"


# Global configuration instance
_config_instance: Optional[EnhancedConfig] = None


def get_config(profile: str = "development") -> EnhancedConfig:
    """
    Get the global configuration instance.
    
    Args:
        profile: Configuration profile to use
        
    Returns:
        EnhancedConfig instance
    """
    global _config_instance
    
    if _config_instance is None:
        _config_instance = EnhancedConfig(profile)
    
    return _config_instance


def reset_config() -> None:
    """Reset the global configuration instance (useful for testing)."""
    global _config_instance
    _config_instance = None


# Backward compatibility alias
config = get_config()
