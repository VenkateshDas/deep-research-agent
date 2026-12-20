"""Utilities for ingesting documents into the Agno knowledge base."""

from __future__ import annotations

import logging
import mimetypes
import os
import importlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from agno.knowledge.chunking.strategy import ChunkingStrategy
from agno.knowledge.reader import Reader, ReaderFactory

from app.config import config
from core.chunking import ChunkingStrategySelector, MetadataEnricher
from core.knowledge_manager import KnowledgeManager, get_knowledge_manager
from core.readers import ExcelReader, ImageMetadataReader
from utils.logger import setup_logger


@dataclass
class IngestionResult:
    """Outcome of attempting to ingest a single content source."""

    source: str
    success: bool
    message: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class KnowledgeIngestionService:
    """High-level helpers for ingesting local files and in-memory streams."""

    IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "bmp", "tiff", "webp", "svg"}
    EXCEL_EXTENSIONS = {"xlsx", "xls"}

    def __init__(self, manager: Optional[KnowledgeManager] = None) -> None:
        self.manager = manager or get_knowledge_manager()
        self.logger = setup_logger(
            "knowledge_ingestion",
            level=logging.DEBUG if config.enable_debug_logging else logging.INFO,
        )
        self.logger.info("KnowledgeIngestionService initialized with debug=%s", config.enable_debug_logging)
        
        # Initialize enhanced chunking components
        self.strategy_selector = ChunkingStrategySelector(embedder=self.manager.embedder)
        self.metadata_enricher = MetadataEnricher()
        self.logger.info(
            "Enhanced RAG pipeline initialized (strategy=%s, reranking=%s, hybrid_search=%s)",
            config.knowledge_chunk_strategy.value,
            config.knowledge_use_reranking,
            config.knowledge_use_hybrid_search,
        )

    async def ingest_paths(
        self,
        paths: Iterable[Path],
        *,
        user_id: Optional[str] = None,
        skip_if_exists: bool = True,
    ) -> List[IngestionResult]:
        results: List[IngestionResult] = []
        for path in paths:
            result = await self.ingest_path(
                path,
                user_id=user_id,
                skip_if_exists=skip_if_exists,
            )
            results.append(result)
        return results

    async def ingest_path(
        self,
        path: Path,
        *,
        original_name: Optional[str] = None,
        mime_type: Optional[str] = None,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        skip_if_exists: bool = True,
    ) -> IngestionResult:
        self.logger.info("Starting ingestion for path: %s (user=%s, session=%s)", path, user_id, session_id)
        
        # Check if knowledge base is available
        knowledge = self.manager.knowledge
        if knowledge is None:
            self.logger.warning("Knowledge base not available - operating in memory-only mode")
            return IngestionResult(
                source=str(path),
                success=False,
                message=(
                    "Knowledge base is not available. File upload temporarily disabled.\n"
                    "To enable file uploads, please ensure the database is running:\n"
                    "• Run 'docker-compose up' to start the database\n"
                    "• Or configure an alternative database in your .env file"
                ),
            )

        file_path = Path(path)
        if not file_path.exists():
            return IngestionResult(
                source=str(path),
                success=False,
                message="File not found.",
            )

        extension = file_path.suffix.lower().lstrip(".")
        if not self._is_extension_allowed(extension):
            return IngestionResult(
                source=file_path.name,
                success=False,
                message=f"Unsupported file type '.{extension}'. Allowed types: {', '.join(config.knowledge_allowed_extensions)}",
            )

        file_size = self._safe_file_size(file_path)
        max_bytes = config.knowledge_max_file_size_mb * 1024 * 1024
        if file_size is not None and file_size > max_bytes:
            return IngestionResult(
                source=file_path.name,
                success=False,
                message=(
                    f"File exceeds configured size limit of {config.knowledge_max_file_size_mb} MB. "
                    f"Current size: {file_size / (1024*1024):.1f} MB."
                ),
                metadata={"file_size_bytes": file_size},
            )

        mime = mime_type or mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
        try:
            reader = self._build_reader(extension=extension, mime_type=mime)
        except ImportError as exc:
            return IngestionResult(
                source=file_path.name,
                success=False,
                message=f"Failed to load file reader: {str(exc)}",
            )

        # Use enhanced chunking strategy selection
        chunk_strategy = self.strategy_selector.select_strategy(
            strategy_type=config.knowledge_chunk_strategy,
            file_path=file_path,
            mime_type=mime,
        )
        self._configure_reader(reader, chunk_strategy)

        # Create enriched metadata using metadata enricher
        source_metadata = self.metadata_enricher.create_source_metadata(
            source=str(file_path),
            source_type="file",
            user_id=user_id,
            session_id=session_id,
            additional_metadata={
                "original_name": original_name or file_path.name,
                "mime_type": mime,
                "file_size_bytes": file_size or 0,
            },
        )
        
        metadata_map = self._merge_metadata(metadata, **source_metadata)

        try:
            self.logger.debug("Calling add_content_async for %s", file_path.name)
            await knowledge.add_content_async(
                name=original_name or file_path.stem,
                path=str(file_path),
                metadata=metadata_map,
                reader=reader,
                upsert=True,
                skip_if_exists=skip_if_exists,
            )
            self.logger.info("Successfully ingested file '%s' into knowledge base.", file_path.name)
            return IngestionResult(
                source=file_path.name,
                success=True,
                message="Ingested successfully.",
                metadata={"file_size_bytes": file_size, "mime_type": mime},
            )
        except Exception as exc:  # pragma: no cover - runtime failure path
            self.logger.error("Failed to ingest '%s': %s", file_path.name, exc, exc_info=True)
            return IngestionResult(
                source=file_path.name,
                success=False,
                message=f"Failed to ingest file: {str(exc)}",
            )

    async def ingest_bytes(
        self,
        data: bytes,
        *,
        filename: str,
        mime_type: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        skip_if_exists: bool = True,
    ) -> IngestionResult:
        suffix = Path(filename).suffix
        with self._temporary_file(data, suffix=suffix) as temp_path:
            return await self.ingest_path(
                temp_path,
                original_name=filename,
                mime_type=mime_type,
                user_id=user_id,
                metadata=metadata,
                skip_if_exists=skip_if_exists,
            )

    async def ingest_url(
        self,
        url: str,
        *,
        title: Optional[str] = None,
        description: Optional[str] = None,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        skip_if_exists: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IngestionResult:
        self.logger.info("Starting URL ingestion: %s (user=%s, session=%s)", url, user_id, session_id)
        
        # Check if knowledge base is available
        knowledge = self.manager.knowledge
        if knowledge is None:
            self.logger.warning("Knowledge base not available for URL ingestion - operating in memory-only mode")
            return IngestionResult(source=url, success=False, message=(
                "Knowledge base is not available. URL ingestion temporarily disabled.\n"
                "To enable URL ingestion, please ensure the database is running:\n"
                "• Run 'docker-compose up' to start the database\n"
                "• Or configure an alternative database in your .env file"
            ))

        cleaned_url = url.strip()
        if not cleaned_url:
            return IngestionResult(source=url, success=False, message="URL is empty.")

        ReaderFactory.clear_cache()
        reader = ReaderFactory.get_reader_for_url(cleaned_url)
        
        # Use enhanced chunking strategy selection
        chunk_strategy = self.strategy_selector.select_strategy(
            strategy_type=config.knowledge_chunk_strategy,
            mime_type="text/html",  # URLs are typically HTML
        )
        self._configure_reader(reader, chunk_strategy)

        # Create enriched metadata using metadata enricher
        source_metadata = self.metadata_enricher.create_source_metadata(
            source=cleaned_url,
            source_type="url",
            user_id=user_id,
            session_id=session_id,
            additional_metadata={
                "original_url": cleaned_url,
                "title": title or "",
                "description": description or "",
            },
        )
        
        metadata_map = self._merge_metadata(metadata, **source_metadata)

        try:
            self.logger.debug("Calling add_content_async for URL %s", cleaned_url)
            await knowledge.add_content_async(
                name=title or cleaned_url,
                url=cleaned_url,
                metadata=metadata_map,
                reader=reader,
                upsert=True,
                skip_if_exists=skip_if_exists,
            )
            self.logger.info("Successfully ingested URL '%s' into knowledge base.", cleaned_url)
            return IngestionResult(
                source=cleaned_url,
                success=True,
                message="URL ingested successfully.",
                metadata={"title": title or "", "description": description or ""},
            )
        except Exception as exc:  # pragma: no cover
            self.logger.error("Failed to ingest URL '%s': %s", cleaned_url, exc, exc_info=True)
            return IngestionResult(
                source=cleaned_url,
                success=False,
                message=f"Failed to ingest URL: {str(exc)}",
            )

    def _is_extension_allowed(self, extension: str) -> bool:
        allowed = {ext.strip().lower() for ext in config.knowledge_allowed_extensions}
        return extension.lower() in allowed

    def _build_reader(self, *, extension: str, mime_type: Optional[str]) -> Reader:
        """Build reader for the given file type. Chunking strategy will be set later."""
        chunk_size = config.knowledge_chunk_size

        if extension in self.EXCEL_EXTENSIONS:
            # Excel reader will get strategy configured later
            return ExcelReader(
                chunk=True,
                chunk_size=chunk_size,
            )

        if (mime_type and mime_type.startswith("image/")) or extension in self.IMAGE_EXTENSIONS:
            return ImageMetadataReader(chunk=False)

        ReaderFactory.clear_cache()
        reader = ReaderFactory.get_reader_for_extension(f".{extension}")
        reader.chunk = True
        reader.chunk_size = chunk_size
        # Chunking strategy will be set by _configure_reader
        return reader

    def _configure_reader(self, reader: Reader, chunk_strategy: ChunkingStrategy) -> None:
        """Configure reader with chunking strategy."""
        # Preserve chunk disablement for image metadata reader
        if isinstance(reader, ImageMetadataReader):
            return
        reader.chunk = True
        reader.chunk_size = config.knowledge_chunk_size
        reader.chunking_strategy = chunk_strategy

    @staticmethod
    def _safe_file_size(path: Path) -> Optional[int]:
        try:
            return path.stat().st_size
        except OSError:
            return None

    @staticmethod
    def _merge_metadata(metadata: Optional[Dict[str, Any]], **extra: Any) -> Dict[str, str]:
        merged: Dict[str, Any] = {}
        if metadata:
            merged.update(metadata)
        merged.update(extra)
        safe_metadata: Dict[str, str] = {}
        for key, value in merged.items():
            if value is None or value == "":
                continue
            if isinstance(value, (list, tuple, set)):
                safe_metadata[str(key)] = ", ".join(str(item) for item in value)
            else:
                safe_metadata[str(key)] = str(value)
        return safe_metadata

    @staticmethod
    def _temporary_file(data: bytes, suffix: str):
        class _TempFile:
            def __init__(self, payload: bytes, suffix: str):
                self.payload = payload
                self.suffix = suffix
                self.path: Optional[Path] = None

            def __enter__(self):
                import tempfile

                fd, name = tempfile.mkstemp(suffix=suffix)
                os.close(fd)
                temp_path = Path(name)
                temp_path.write_bytes(self.payload)
                self.path = temp_path
                return temp_path

            def __exit__(self, exc_type, exc_val, exc_tb):
                if self.path and self.path.exists():
                    try:
                        self.path.unlink()
                    except OSError:
                        pass

        return _TempFile(data, suffix)


_INGESTION_SERVICE: Optional[KnowledgeIngestionService] = None


def get_ingestion_service() -> KnowledgeIngestionService:
    global _INGESTION_SERVICE
    if _INGESTION_SERVICE is None:
        _INGESTION_SERVICE = KnowledgeIngestionService()
    return _INGESTION_SERVICE


__all__ = ["KnowledgeIngestionService", "IngestionResult", "get_ingestion_service"]
