"""Model manager specialized for OpenRouter with fallback support."""
import os
from typing import Optional, Any, Callable, Dict, List, Sequence

from openai import OpenAI

from utils.logger import setup_logger
from optimization.performance_optimizer import get_performance_optimizer

logger = setup_logger("model_manager")


class ModelManager:
    """Manages OpenRouter models with fallback logic."""

    PROVIDER_OPENROUTER = "openrouter"

    # OpenRouter: free models that support tool calling
    _OPENROUTER_PRIMARY_MODELS: List[str] = [
        "openai/gpt-5-mini",
        "openai/gpt-4.1-mini"
    ]
    _OPENROUTER_FALLBACK_MODELS: List[str] = [
        "google/gemini-2.5-flash-preview-09-2025",
    ]

    def __init__(
        self,
        provider: str = PROVIDER_OPENROUTER,
        openrouter_api_key: str = "",
        openrouter_base_url: str = "https://openrouter.ai/api/v1",
        openai_api_key: str = "",
        openai_base_url: str = "https://api.openai.com/v1",
        use_nitro: bool = True,
    ):
        """
        Initialize model manager with provider specific configuration.

        Args:
            provider: Selected provider identifier (only OpenRouter is supported)
            openrouter_api_key: OpenRouter API key
            openrouter_base_url: OpenRouter base URL
            openai_api_key: Optional OpenAI API key for embeddings
            openai_base_url: Optional OpenAI-compatible base URL
            use_nitro: Whether to use :nitro suffix for speed optimization (default: True)
        """
        normalized_provider = (provider or self.PROVIDER_OPENROUTER).strip().lower()
        if normalized_provider and normalized_provider != self.PROVIDER_OPENROUTER:
            raise ValueError(
                f"Unsupported provider: {provider}. Only '{self.PROVIDER_OPENROUTER}' is supported."
            )

        self.provider = self.PROVIDER_OPENROUTER
        self.openrouter_api_key = (openrouter_api_key or "").strip()
        self.openrouter_base_url = (openrouter_base_url or "").strip() or "https://openrouter.ai/api/v1"
        self.openai_api_key = (openai_api_key or "").strip()
        self.openai_base_url = (openai_base_url or "").strip() or "https://api.openai.com/v1"
        self.current_model_index = 0
        self._client_configured = False
        self.use_nitro = use_nitro

        self.api_key = self.openrouter_api_key
        self.base_url = self.openrouter_base_url

        # Apply :nitro suffix if enabled for speed optimization
        self.primary_models = [
            f"{model}:nitro" if use_nitro and ":nitro" not in model else model
            for model in self._OPENROUTER_PRIMARY_MODELS
        ]
        self.fallback_models = [
            f"{model}:nitro" if use_nitro and ":nitro" not in model else model
            for model in self._OPENROUTER_FALLBACK_MODELS
        ]

        self.all_models = self.primary_models + self.fallback_models

        # Lazily initialized helpers
        self._chat_callable: Optional[Callable[[Sequence[Dict[str, str]]], str]] = None
        self._embedding_callable: Optional[Callable[[List[str]], List[List[float]]]] = None
        self.optimizer = get_performance_optimizer()

    def configure_client(self) -> None:
        """Configure provider-specific clients, if required."""
        if self._client_configured:
            return

        if not self.api_key:
            logger.warning("OpenRouter API key not configured; client setup skipped.")

        self._client_configured = True

    def get_client(self, model_id: Optional[str] = None) -> Optional[Any]:
        """
        Get provider specific client (OpenAI for OpenRouter and OpenAI).

        Args:
            model_id: Specific model ID to use (optional)

        Returns:
            Configured client instance or None if not applicable
        """
        if not self.api_key:
            logger.warning("OpenRouter API key missing; cannot create OpenAI-compatible client.")
            return None

        return OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
    
    def get_current_model(self) -> str:
        """Get the current model ID."""
        return self.all_models[self.current_model_index]

    def get_default_refiner_model(self) -> Optional[str]:
        """Return the model identifier used for query refinement based on provider."""
        # Use a cheaper model for query refinement - prefer the first primary model
        # which is typically faster/cheaper than the main model
        return self.primary_models[0] if self.primary_models else None

    def get_refiner_chat_callable(self, refiner_model: Optional[str] = None) -> Optional[Callable[[Sequence[Dict[str, str]]], str]]:
        """
        Provide a callable specifically for query refinement using a cheaper/faster model.
        
        Args:
            refiner_model: Optional specific model to use for refinement. 
                         If None, uses get_default_refiner_model()
        
        Returns:
            Callable that accepts chat messages and returns assistant text
        """
        if not self.api_key:
            logger.warning("OpenRouter API key not configured; query refinement LLM will be disabled.")
            return None

        # Use specified refiner model or default to cheapest option
        model_to_use = refiner_model or self.get_default_refiner_model() or self.primary_models[0] if self.primary_models else None
        if not model_to_use:
            logger.warning("No refiner model available")
            return None

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        logger.info(f"Initializing query refiner with OpenRouter model: {model_to_use}")

        def _call(messages: Sequence[Dict[str, str]]) -> str:
            sanitized_messages: List[Dict[str, str]] = []
            for message in messages:
                content = (message.get("content") or "").strip()
                if not content:
                    continue
                role = (message.get("role") or "user").lower()
                sanitized_messages.append({
                    "role": role if role in {"system", "user", "assistant"} else "user",
                    "content": content,
                })

            if not sanitized_messages:
                return ""

            try:
                response = client.chat.completions.create(
                    model=model_to_use,
                    messages=sanitized_messages,
                    temperature=0.2,
                    top_p=0.9,
                    max_tokens=256,
                )
            except Exception as exc:  # pragma: no cover - defensive logging
                logger.warning("OpenRouter query refinement call failed: %s", exc)
                return ""

            choices = getattr(response, "choices", [])
            if not choices:
                return ""

            first_choice = choices[0]
            message = getattr(first_choice, "message", None)
            if message and getattr(message, "content", None):
                return message.content.strip()

            content = getattr(first_choice, "text", None)
            if isinstance(content, str):
                return content.strip()

            return ""

        return _call

    def get_chat_callable(self) -> Optional[Callable[[Sequence[Dict[str, str]]], str]]:
        """
        Provide a callable that accepts chat messages and returns assistant text.
        """
        if self._chat_callable is not None:
            return self._chat_callable

        if not self.api_key:
            logger.warning("OpenRouter API key not configured; query refinement LLM will be disabled.")
            return None

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        refiner_model = self.get_default_refiner_model() or self.get_current_model()
        logger.info(f"Initializing query refiner with OpenRouter model: {refiner_model}")

        def _call(messages: Sequence[Dict[str, str]]) -> str:
            sanitized_messages: List[Dict[str, str]] = []
            for message in messages:
                content = (message.get("content") or "").strip()
                if not content:
                    continue
                role = (message.get("role") or "user").lower()
                sanitized_messages.append({
                    "role": role if role in {"system", "user", "assistant"} else "user",
                    "content": content,
                })

            if not sanitized_messages:
                return ""

            try:
                response = client.chat.completions.create(
                    model=refiner_model,
                    messages=sanitized_messages,
                    temperature=0.2,
                    top_p=0.9,
                    max_tokens=256,
                )
            except Exception as exc:  # pragma: no cover - defensive logging
                logger.warning("OpenRouter query refinement call failed: %s", exc)
                return ""

            choices = getattr(response, "choices", [])
            if not choices:
                return ""

            first_choice = choices[0]
            message = getattr(first_choice, "message", None)
            if message and getattr(message, "content", None):
                return message.content.strip()

            content = getattr(first_choice, "text", None)
            if isinstance(content, str):
                return content.strip()

            return ""

        self._chat_callable = _call
        return self._chat_callable

    def get_embedding_callable(self) -> Optional[Callable[[List[str]], List[List[float]]]]:
        """
        Provide a callable that converts a list of strings into embeddings.
        """
        if self._embedding_callable is not None:
            return self._embedding_callable

        api_key = os.getenv("OPENAI_API_KEY") or self.openrouter_api_key or self.api_key
        if not api_key:
            logger.warning("OpenAI API key not configured; embedding callable unavailable.")
            return None

        base_url = os.getenv("OPENAI_BASE_URL")
        if not base_url:
            if os.getenv("OPENAI_API_KEY"):
                base_url = "https://api.openai.com/v1"
            else:
                base_url = self.openrouter_base_url or "https://openrouter.ai/api/v1"

        client = OpenAI(api_key=api_key, base_url=base_url)
        model = "text-embedding-3-small"

        def _embed(texts: List[str]) -> List[List[float]]:
            if not texts:
                return []
            
            # Use optimizer to cache embedding results
            return self.optimizer.get_embedding_cached_result(
                texts=texts,
                ttl=3600,  # Cache for 1 hour
                embedding_function=lambda t: [item.embedding for item in client.embeddings.create(model=model, input=t).data]
            )

        self._embedding_callable = _embed
        return self._embedding_callable
    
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
