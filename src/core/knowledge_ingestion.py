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

from agno.knowledge.chunking.agentic import AgenticChunking  # type: ignore
from agno.knowledge.chunking.document import DocumentChunking
from agno.knowledge.chunking.fixed import FixedSizeChunking
from agno.knowledge.chunking.recursive import RecursiveChunking
from agno.knowledge.chunking.semantic import SemanticChunking  # type: ignore
from agno.knowledge.chunking.strategy import ChunkingStrategy
from agno.knowledge.reader import Reader, ReaderFactory

from app.config import config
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
        metadata: Optional[Dict[str, Any]] = None,
        skip_if_exists: bool = True,
    ) -> IngestionResult:
        knowledge = self.manager.knowledge
        if knowledge is None:
            return IngestionResult(
                source=str(path),
                success=False,
                message="Knowledge base is not configured.",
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
                message=f"Unsupported file type '.{extension}'.",
            )

        file_size = self._safe_file_size(file_path)
        max_bytes = config.knowledge_max_file_size_mb * 1024 * 1024
        if file_size is not None and file_size > max_bytes:
            return IngestionResult(
                source=file_path.name,
                success=False,
                message=(
                    f"File exceeds configured size limit of {config.knowledge_max_file_size_mb} MB."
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
                message=str(exc),
            )

        chunk_strategy = self._build_chunking_strategy()
        self._configure_reader(reader, chunk_strategy)

        metadata_map = self._merge_metadata(
            metadata,
            original_name=original_name or file_path.name,
            mime_type=mime,
            file_size_bytes=file_size or 0,
            uploaded_by=user_id or "",
            ingested_at=datetime.now(timezone.utc).isoformat(),
            source_type="file",
        )

        try:
            await knowledge.add_content_async(
                name=original_name or file_path.stem,
                path=str(file_path),
                metadata=metadata_map,
                reader=reader,
                upsert=True,
                skip_if_exists=skip_if_exists,
            )
            self.logger.info("Ingested file '%s' into knowledge base.", file_path.name)
            return IngestionResult(
                source=file_path.name,
                success=True,
                message="Ingested successfully.",
                metadata={"file_size_bytes": file_size, "mime_type": mime},
            )
        except Exception as exc:  # pragma: no cover - runtime failure path
            self.logger.error("Failed to ingest '%s': %s", file_path.name, exc)
            return IngestionResult(
                source=file_path.name,
                success=False,
                message=str(exc),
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
        skip_if_exists: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IngestionResult:
        knowledge = self.manager.knowledge
        if knowledge is None:
            return IngestionResult(source=url, success=False, message="Knowledge base is not configured.")

        cleaned_url = url.strip()
        if not cleaned_url:
            return IngestionResult(source=url, success=False, message="URL is empty.")

        ReaderFactory.clear_cache()
        reader = ReaderFactory.get_reader_for_url(cleaned_url)
        chunk_strategy = self._build_chunking_strategy()
        self._configure_reader(reader, chunk_strategy)

        metadata_map = self._merge_metadata(
            metadata,
            original_url=cleaned_url,
            uploaded_by=user_id or "",
            ingested_at=datetime.now(timezone.utc).isoformat(),
            description=description or "",
            source_type="url",
        )

        try:
            await knowledge.add_content_async(
                name=title or cleaned_url,
                url=cleaned_url,
                metadata=metadata_map,
                reader=reader,
                upsert=True,
                skip_if_exists=skip_if_exists,
            )
            self.logger.info("Ingested URL '%s' into knowledge base.", cleaned_url)
            return IngestionResult(
                source=cleaned_url,
                success=True,
                message="URL ingested successfully.",
                metadata={"title": title or "", "description": description or ""},
            )
        except Exception as exc:  # pragma: no cover
            self.logger.error("Failed to ingest URL '%s': %s", cleaned_url, exc)
            return IngestionResult(
                source=cleaned_url,
                success=False,
                message=str(exc),
            )

    def _is_extension_allowed(self, extension: str) -> bool:
        allowed = {ext.strip().lower() for ext in config.knowledge_allowed_extensions}
        return extension.lower() in allowed

    def _build_reader(self, *, extension: str, mime_type: Optional[str]) -> Reader:
        chunk_size = config.knowledge_chunk_size
        chunk_strategy = self._build_chunking_strategy()

        if extension in self.EXCEL_EXTENSIONS:
            return ExcelReader(
                chunk=True,
                chunk_size=chunk_size,
                chunking_strategy=chunk_strategy,
            )

        if (mime_type and mime_type.startswith("image/")) or extension in self.IMAGE_EXTENSIONS:
            return ImageMetadataReader(chunk=False)

        ReaderFactory.clear_cache()
        reader = ReaderFactory.get_reader_for_extension(f".{extension}")
        reader.chunk = True
        reader.chunk_size = chunk_size
        reader.chunking_strategy = chunk_strategy
        return reader

    def _configure_reader(self, reader: Reader, chunk_strategy: ChunkingStrategy) -> None:
        # Preserve chunk disablement for image metadata reader
        if isinstance(reader, ImageMetadataReader):
            return
        reader.chunk = True
        reader.chunk_size = config.knowledge_chunk_size
        reader.chunking_strategy = chunk_strategy

    def _build_chunking_strategy(self) -> ChunkingStrategy:
        strategy = config.knowledge_chunk_strategy
        size = config.knowledge_chunk_size
        overlap = config.knowledge_chunk_overlap

        try:
            if strategy == "semantic":
                try:
                    importlib.import_module("chonkie")
                except ImportError:
                    self.logger.warning(
                        "Semantic chunking requested but the optional 'chonkie' dependency is missing. "
                        "Falling back to document-based chunking."
                    )
                    return DocumentChunking(chunk_size=size, overlap=overlap)
                return SemanticChunking(embedder=self.manager.embedder, chunk_size=size, similarity_threshold=0.5)
            if strategy == "fixed":
                return FixedSizeChunking(chunk_size=size, overlap=overlap)
            if strategy == "agentic":
                return AgenticChunking(max_chunk_size=size)
            if strategy == "recursive":
                return RecursiveChunking(chunk_size=size, overlap=overlap)
            return DocumentChunking(chunk_size=size, overlap=overlap)
        except Exception as exc:  # pragma: no cover - fallback path when deps missing
            self.logger.warning(
                "Falling back to document chunking due to chunk strategy error: %s", exc
            )
            return DocumentChunking(chunk_size=size, overlap=overlap)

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
