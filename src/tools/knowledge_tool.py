"""Tool for ingesting URLs into the knowledge base on demand."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from agno.tools import Toolkit

from core import IngestionResult, get_ingestion_service
from utils.logger import setup_logger


class KnowledgeIngestionTool(Toolkit):
    """Expose a tool that can remember external URLs in the knowledge base."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(name="knowledge_ingestion", tools=[self.remember_url], **kwargs)
        self.ingestion_service = get_ingestion_service()
        self.logger = setup_logger("knowledge_ingestion_tool")

    def remember_url(
        self,
        url: str,
        title: Optional[str] = None,
        description: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> str:
        """
        Ingest a URL into the knowledge base.

        Args:
            url: The URL to ingest.
            title: Optional title for the document stored in the KB.
            description: Optional description or summary for context.
            user_id: Optional user identifier for auditing.

        Returns:
            Status message indicating success or failure.
        """
        result: IngestionResult = self._run_async(
            self.ingestion_service.ingest_url(
                url=url,
                title=title,
                description=description,
                user_id=user_id,
            )
        )

        if result.success:
            self.logger.info("URL remembered: %s", url)
            return (
                f"Stored '{url}' in the knowledge base."
                f" {result.message}"
            )
        self.logger.warning("Failed to remember URL '%s': %s", url, result.message)
        return f"Unable to store '{url}' in the knowledge base: {result.message}"

    def _run_async(self, coro: Any) -> Any:
        """Execute an async coroutine safely even if another loop is running."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            new_loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(new_loop)
                return new_loop.run_until_complete(coro)
            finally:
                try:
                    new_loop.run_until_complete(new_loop.shutdown_asyncgens())
                except Exception:
                    pass
                asyncio.set_event_loop(None)
                new_loop.close()

        return asyncio.run(coro)


__all__ = ["KnowledgeIngestionTool"]
