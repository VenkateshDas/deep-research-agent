"""Model manager for LLM providers with fallback support."""
from typing import Optional, Any, List
from urllib.parse import urlparse
from openai import OpenAI
from utils.logger import setup_logger

logger = setup_logger("model_manager")


class ModelManager:
    """Manages multiple LLM providers with fallback logic."""

    PROVIDER_OPENROUTER = "openrouter"
    PROVIDER_GEMINI = "gemini"

    # OpenRouter: free models that support tool calling
    _OPENROUTER_PRIMARY_MODELS: List[str] = [
        "deepseek/deepseek-chat-v3.1:free",
        "deepseek/deepseek-r1-0528:free",
        "meta-llama/llama-3.3-8b-instruct:free",
    ]
    _OPENROUTER_FALLBACK_MODELS: List[str] = [
        "mistralai/mistral-small-3.1-24b-instruct:free",
    ]

    # Gemini: provided models (primary -> fallback)
    _GEMINI_PRIMARY_MODELS: List[str] = [
        "gemini-2.5-flash",
    ]
    _GEMINI_FALLBACK_MODELS: List[str] = [
        "gemma-3-27b",
    ]

    def __init__(
        self,
        provider: str,
        openrouter_api_key: str = "",
        openrouter_base_url: str = "https://openrouter.ai/api/v1",
        gemini_api_key: str = "",
        gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/",
    ):
        """
        Initialize model manager with provider specific configuration.

        Args:
            provider: Selected provider identifier
            openrouter_api_key: OpenRouter API key
            openrouter_base_url: OpenRouter base URL
            gemini_api_key: Google Gemini API key
            gemini_base_url: Google Gemini base URL (OpenAI-compatible endpoint)
        """
        self.provider = provider.strip().lower()
        self.current_model_index = 0
        self._client_configured = False

        if self.provider == self.PROVIDER_OPENROUTER:
            self.api_key = openrouter_api_key
            self.base_url = openrouter_base_url
            self.primary_models = list(self._OPENROUTER_PRIMARY_MODELS)
            self.fallback_models = list(self._OPENROUTER_FALLBACK_MODELS)
        elif self.provider == self.PROVIDER_GEMINI:
            self.api_key = gemini_api_key
            self.base_url = gemini_base_url
            self.primary_models = list(self._GEMINI_PRIMARY_MODELS)
            self.fallback_models = list(self._GEMINI_FALLBACK_MODELS)
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

        self.all_models = self.primary_models + self.fallback_models

    def configure_client(self) -> None:
        """Configure provider-specific clients, if required."""
        if self._client_configured:
            return

        if self.provider == self.PROVIDER_GEMINI:
            # Configure google-generativeai client if available
            try:
                import os
                import google.generativeai as genai  # type: ignore

                # Ensure GOOGLE_API_KEY is set for downstream libraries
                if self.api_key:
                    os.environ.setdefault("GOOGLE_API_KEY", self.api_key)

                client_options = None
                if self.base_url:
                    normalized_endpoint = self._normalize_gemini_base_url(self.base_url)
                    if normalized_endpoint:
                        client_options = {"api_endpoint": normalized_endpoint}

                if client_options:
                    genai.configure(api_key=self.api_key, client_options=client_options)
                else:
                    genai.configure(api_key=self.api_key)

                logger.info("Configured google-generativeai client for Gemini provider")
            except ImportError:
                logger.warning(
                    "google-generativeai package not available; Gemini client configuration skipped"
                )
            except Exception as exc:
                logger.warning(f"Failed to configure google-generativeai client: {exc}")

        self._client_configured = True

    def _normalize_gemini_base_url(self, base_url: str) -> Optional[str]:
        """Normalize Gemini base URL for google-generativeai client options."""
        parsed = urlparse(base_url.strip())
        if not parsed.scheme or not parsed.netloc:
            return base_url.rstrip("/")

        endpoint = f"{parsed.scheme}://{parsed.netloc}"
        if parsed.path and parsed.path not in ("/", ""):
            endpoint = f"{endpoint}{parsed.path.rstrip('/')}"
        return endpoint

    def get_client(self, model_id: Optional[str] = None) -> Optional[Any]:
        """
        Get provider specific client (OpenAI for OpenRouter).
        
        Args:
            model_id: Specific model ID to use (optional)
            
        Returns:
            Configured client instance or None if not applicable
        """
        if self.provider == self.PROVIDER_OPENROUTER:
            return OpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
        return None
    
    def get_current_model(self) -> str:
        """Get the current model ID."""
        return self.all_models[self.current_model_index]
    
    def fallback_to_next_model(self) -> bool:
        """
        Switch to the next available model.
        
        Returns:
            True if fallback successful, False if no more models
        """
        self.current_model_index += 1
        if self.current_model_index >= len(self.all_models):
            logger.error("No more fallback models available")
            self.current_model_index = 0  # Reset
            return False
        
        logger.info(f"Falling back to model: {self.get_current_model()}")
        return True
    
    def reset_to_primary(self):
        """Reset to the primary model."""
        self.current_model_index = 0
        logger.info(f"Reset to primary model: {self.get_current_model()}")
