"""Custom knowledge readers for formats not covered by Agno defaults."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import IO, Any, List, Optional, Sequence, Union
from uuid import uuid4

from agno.knowledge.chunking.document import DocumentChunking
from agno.knowledge.chunking.strategy import ChunkingStrategy, ChunkingStrategyType
from agno.knowledge.document.base import Document
from agno.knowledge.reader.base import Reader
from agno.knowledge.types import ContentType


class ExcelReader(Reader):
    """Reader that converts Excel spreadsheets into markdown tables."""

    def __init__(
        self,
        chunk: bool = True,
        chunk_size: int = 5000,
        chunking_strategy: Optional[ChunkingStrategy] = None,
        max_rows_per_sheet: int = 500,
    ) -> None:
        super().__init__(chunk=chunk, chunk_size=chunk_size, chunking_strategy=chunking_strategy)
        self.max_rows_per_sheet = max_rows_per_sheet

    @classmethod
    def get_supported_chunking_strategies(cls) -> List[ChunkingStrategyType]:
        return [
            ChunkingStrategyType.DOCUMENT_CHUNKER,
            ChunkingStrategyType.FIXED_SIZE_CHUNKER,
            ChunkingStrategyType.SEMANTIC_CHUNKER,
            ChunkingStrategyType.AGENTIC_CHUNKER,
            ChunkingStrategyType.RECURSIVE_CHUNKER,
        ]

    @classmethod
    def get_supported_content_types(cls) -> List[ContentType]:
        return [ContentType.XLSX, ContentType.XLS, ContentType.CSV]

    def read(self, file: Union[Path, IO[Any]], name: Optional[str] = None) -> List[Document]:
        try:
            from openpyxl import load_workbook
        except ImportError as exc:  # pragma: no cover - dependency missing
            raise ImportError("`openpyxl` is required to ingest Excel files. Install it via `pip install openpyxl`.") from exc

        stream: Union[str, BytesIO] = str(file)
        if not isinstance(file, Path):
            if hasattr(file, "seek"):
                file.seek(0)
            stream = BytesIO(file.read())  # type: ignore[arg-type]

        workbook = load_workbook(filename=stream, data_only=True, read_only=True)
        base_name = name or (Path(file).stem if isinstance(file, Path) else "excel_file")

        documents: List[Document] = []
        for sheet in workbook.worksheets:
            rows: Sequence[Sequence[Any]] = list(sheet.iter_rows(values_only=True))[: self.max_rows_per_sheet]
            table_text = self._rows_to_markdown(rows)
            if len(rows) == 0:
                table_text = "_Empty sheet_"
            truncated = len(list(sheet.iter_rows(values_only=True))) > self.max_rows_per_sheet
            if truncated:
                table_text += (
                    f"\n\n> Note: Sheet truncated to the first {self.max_rows_per_sheet} rows "
                    "for ingestion efficiency."
                )

            metadata = {
                "sheet_name": sheet.title,
                "total_rows": sheet.max_row,
                "total_columns": sheet.max_column,
                "truncated": truncated,
            }
            document = Document(
                id=str(uuid4()),
                name=f"{base_name}::{sheet.title}",
                content=f"# Sheet: {sheet.title}\n\n{table_text}",
                meta_data=metadata,
            )
            if self.chunk:
                documents.extend(self.chunk_document(document))
            else:
                documents.append(document)
        return documents

    async def async_read(self, file: Union[Path, IO[Any]], name: Optional[str] = None) -> List[Document]:
        return await asyncio.to_thread(self.read, file, name)

    def _rows_to_markdown(self, rows: Sequence[Sequence[Any]]) -> str:
        if not rows:
            return ""

        def _normalize(row: Sequence[Any]) -> List[str]:
            return ["" if cell is None else str(cell).strip() for cell in row]

        normalized_rows = [_normalize(row) for row in rows]
        header = normalized_rows[0]
        body = normalized_rows[1:] if len(normalized_rows) > 1 else []

        # If header is empty, synthesize column names
        if all(col == "" for col in header):
            header = [f"Column {idx + 1}" for idx in range(len(header))]

        separator = ["---" for _ in header]
        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(separator) + " |",
        ]
        for row in body:
            # Pad rows to header width
            padded = list(row) + [""] * (len(header) - len(row))
            lines.append("| " + " | ".join(padded[: len(header)]) + " |")

        return "\n".join(lines)


class ImageMetadataReader(Reader):
    """Reader that converts image metadata into descriptive text for embedding."""

    def __init__(
        self,
        chunk: bool = False,
        chunk_size: int = 2000,
        chunking_strategy: Optional[ChunkingStrategy] = None,
    ) -> None:
        super().__init__(
            chunk=chunk,
            chunk_size=chunk_size,
            chunking_strategy=chunking_strategy or DocumentChunking(chunk_size=chunk_size),
        )

    @classmethod
    def get_supported_chunking_strategies(cls) -> List[ChunkingStrategyType]:
        return [
            ChunkingStrategyType.DOCUMENT_CHUNKER,
            ChunkingStrategyType.FIXED_SIZE_CHUNKER,
        ]

    @classmethod
    def get_supported_content_types(cls) -> List[ContentType]:
        return [ContentType.FILE]

    def read(self, file: Union[Path, IO[Any]], name: Optional[str] = None) -> List[Document]:
        try:
            from PIL import Image, ImageStat
        except ImportError as exc:  # pragma: no cover - dependency missing
            raise ImportError("`Pillow` is required to ingest images. Install it via `pip install Pillow`.") from exc

        img_stream: Union[str, IO[Any]] = str(file)
        if not isinstance(file, Path):
            img_stream = file
            if hasattr(file, "seek"):
                file.seek(0)

        with Image.open(img_stream) as img:
            width, height = img.size
            mode = img.mode
            img_format = (img.format or "").upper()
            info = {
                "dpi": img.info.get("dpi"),
                "icc_profile": bool(img.info.get("icc_profile")),
                "is_animated": getattr(img, "is_animated", False),
                "n_frames": getattr(img, "n_frames", 1),
            }

            try:
                stat = ImageStat.Stat(img.convert("RGB"))
                mean_color = [round(val, 2) for val in stat.mean]
            except Exception:  # pragma: no cover - best effort metadata
                mean_color = []

        file_size = None
        if isinstance(file, Path):
            try:
                file_size = file.stat().st_size
            except (OSError, IOError):
                file_size = None
        elif hasattr(img_stream, "getbuffer"):
            file_size = len(img_stream.getbuffer())  # type: ignore[arg-type]

        doc_name = name or (Path(file).stem if isinstance(file, Path) else "image")
        details = [
            f"# Image Metadata: {doc_name}",
            "",
            f"- Format: {img_format or 'Unknown'}",
            f"- Dimensions: {width} × {height} pixels",
            f"- Mode: {mode}",
            f"- Aspect Ratio: {round(width / height, 4) if height else 'Unknown'}",
        ]
        if file_size is not None:
            details.append(f"- File Size: {round(file_size / 1024, 2)} KB")
        if mean_color:
            details.append(f"- Average RGB: {mean_color}")
        if info["dpi"]:
            details.append(f"- DPI: {info['dpi']}")
        if info["is_animated"]:
            details.append(f"- Frames: {info['n_frames']}")
        details.append("")
        details.append("This textual summary allows semantic indexing of the image file.")

        document = Document(
            id=str(uuid4()),
            name=f"{doc_name} (image)",
            content="\n".join(details),
            meta_data={
                "type": "image",
                "format": img_format,
                "width": width,
                "height": height,
                "mode": mode,
                "file_size": file_size,
                "average_rgb": mean_color,
            },
        )
        return [document]

    async def async_read(self, file: Union[Path, IO[Any]], name: Optional[str] = None) -> List[Document]:
        return await asyncio.to_thread(self.read, file, name)


__all__ = ["ExcelReader", "ImageMetadataReader"]
