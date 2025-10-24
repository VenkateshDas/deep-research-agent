"""Tool for searching the knowledge base with proper source citations."""

from __future__ import annotations

import asyncio
from typing import Any, List, Optional

from agno.tools import Toolkit

from core import get_knowledge_manager
from utils.logger import setup_logger


class KnowledgeSearchTool(Toolkit):
    """
    Search tool for querying the knowledge base and returning structured results with citations.

    This tool formats knowledge base results similar to web search results,
    providing clear source attribution for proper citation in responses.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(name="knowledge_search", tools=[self.search_knowledge], **kwargs)
        self.knowledge_manager = get_knowledge_manager()
        self.logger = setup_logger("knowledge_search_tool")

    def search_knowledge(
        self,
        query: str,
        num_results: Optional[int] = None,
    ) -> str:
        """
        Search the internal knowledge base for relevant documents and information.

        Use this tool to search through previously uploaded files (PDFs, documents, etc.)
        and stored URLs. This should be your FIRST step before doing web searches.

        Args:
            query: The search query or question to look up in the knowledge base.
            num_results: Maximum number of results to return (default: 5).

        Returns:
            Formatted search results with source citations, or a message if no results found.
        """
        if not query or not query.strip():
            return "Error: Search query cannot be empty."

        num_results = num_results or 5
        num_results = max(1, min(num_results, 10))  # Limit between 1-10

        knowledge = self.knowledge_manager.knowledge
        if knowledge is None:
            self.logger.warning("Knowledge base is not configured")
            return (
                "Knowledge base is not available. "
                "Please use web search to find information."
            )

        try:
            self.logger.info(f"Searching knowledge base for: {query}")

            # Perform asynchronous search
            search_results = self._run_async(
                knowledge.async_search(query=query, max_results=num_results)
            )

            if not search_results:
                self.logger.info("No results found in knowledge base")
                return (
                    f"No results found in the knowledge base for '{query}'. "
                    "Consider using web search to find this information."
                )

            # Format results with proper citations
            formatted_output = self._format_results(query, search_results)
            self.logger.info(f"Returned {len(search_results)} knowledge base results")

            return formatted_output

        except Exception as e:
            self.logger.error(f"Error during knowledge base search: {str(e)}")
            return f"Error searching knowledge base: {str(e)}"

    def _format_results(self, query: str, results: List[Any]) -> str:
        """
        Format knowledge base search results with source citations.

        Args:
            query: Original search query
            results: List of search results from knowledge base

        Returns:
            Formatted markdown string with citations
        """
        lines = [
            f"# Knowledge Base Search: {query}",
            "",
            "### Summary",
            f"Found {len(results)} relevant documents in the knowledge base.",
            "",
            "### Sources",
            "",
        ]

        for idx, result in enumerate(results, 1):
            # Extract metadata from result
            doc_name = self._extract_doc_name(result)
            doc_type = self._extract_doc_type(result)
            content = self._extract_content(result)
            metadata = self._extract_metadata(result)

            # Format source header
            lines.append(f"#### [{idx}] {doc_name}")

            # Add metadata if available
            metadata_items = []
            if doc_type:
                metadata_items.append(f"**Type:** {doc_type}")

            # Add additional metadata fields
            if metadata:
                if metadata.get('original_name'):
                    metadata_items.append(f"**File:** {metadata['original_name']}")
                if metadata.get('original_url'):
                    metadata_items.append(f"**URL:** {metadata['original_url']}")
                if metadata.get('uploaded_by'):
                    metadata_items.append(f"**Uploaded by:** {metadata['uploaded_by']}")
                if metadata.get('ingested_at'):
                    metadata_items.append(f"**Ingested:** {metadata['ingested_at']}")

            if metadata_items:
                lines.append(f"- {' | '.join(metadata_items)}")
                lines.append("")

            # Add content excerpt
            if content:
                # Truncate if too long
                max_words = 300
                words = content.split()
                if len(words) > max_words:
                    excerpt = ' '.join(words[:max_words]) + "..."
                else:
                    excerpt = content

                lines.append(excerpt)
                lines.append("")
            else:
                lines.append("_Content not available_")
                lines.append("")

        # Add citation instructions
        lines.extend([
            "---",
            "",
            "**Citation Instructions:**",
            f"- Reference sources using [1], [2], [3], etc.",
            f"- Total sources available: {len(results)}",
            f"- All sources are from the internal knowledge base",
            "",
        ])

        return "\n".join(lines)

    def _extract_doc_name(self, result: Any) -> str:
        """Extract document name from search result."""
        # Try various attribute names that might contain the document name
        if hasattr(result, 'name') and result.name:
            return str(result.name)
        if hasattr(result, 'meta_data') and isinstance(result.meta_data, dict):
            name = result.meta_data.get('name') or result.meta_data.get('original_name')
            if name:
                return str(name)
        if hasattr(result, 'metadata') and isinstance(result.metadata, dict):
            name = result.metadata.get('name') or result.metadata.get('original_name')
            if name:
                return str(name)
        return "Untitled Document"

    def _extract_doc_type(self, result: Any) -> Optional[str]:
        """Extract document type from search result."""
        if hasattr(result, 'meta_data') and isinstance(result.meta_data, dict):
            doc_type = (
                result.meta_data.get('source_type') or
                result.meta_data.get('mime_type') or
                result.meta_data.get('type')
            )
            if doc_type:
                return str(doc_type)
        if hasattr(result, 'metadata') and isinstance(result.metadata, dict):
            doc_type = (
                result.metadata.get('source_type') or
                result.metadata.get('mime_type') or
                result.metadata.get('type')
            )
            if doc_type:
                return str(doc_type)
        return None

    def _extract_content(self, result: Any) -> str:
        """Extract content text from search result."""
        # Try various attribute names
        if hasattr(result, 'content') and result.content:
            return str(result.content)
        if hasattr(result, 'text') and result.text:
            return str(result.text)
        if hasattr(result, 'chunk') and result.chunk:
            return str(result.chunk)
        if hasattr(result, 'page_content') and result.page_content:
            return str(result.page_content)
        return ""

    def _extract_metadata(self, result: Any) -> dict:
        """Extract metadata dictionary from search result."""
        if hasattr(result, 'meta_data') and isinstance(result.meta_data, dict):
            return result.meta_data
        if hasattr(result, 'metadata') and isinstance(result.metadata, dict):
            return result.metadata
        return {}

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


__all__ = ["KnowledgeSearchTool"]
