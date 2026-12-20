from pathlib import Path

from core.knowledge_ingestion import KnowledgeIngestionService
from core.readers import ExcelReader, ImageMetadataReader
from app.config import config
import core.knowledge_ingestion as knowledge_ingestion


def test_excel_reader_converts_to_markdown(tmp_path: Path):
    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Data"
    sheet.append(["Name", "Value"])
    sheet.append(["Alice", 42])
    sheet.append(["Bob", 99])

    excel_path = tmp_path / "sample.xlsx"
    workbook.save(excel_path)

    reader = ExcelReader(chunk=False)
    documents = reader.read(excel_path, name="Sample Workbook")

    assert len(documents) == 1
    content = documents[0].content
    assert "# Sheet: Data" in content
    assert "| Name | Value |" in content
    assert "Alice" in content
    assert "Bob" in content


def test_image_metadata_reader_extracts_details(tmp_path: Path):
    from PIL import Image

    image_path = tmp_path / "test.png"
    Image.new("RGB", (16, 9), color=(255, 0, 0)).save(image_path)

    reader = ImageMetadataReader()
    documents = reader.read(image_path, name="Test Image")

    assert len(documents) == 1
    document = documents[0]
    assert "Image Metadata" in document.content
    assert document.meta_data["width"] == 16
    assert document.meta_data["height"] == 9
    assert document.meta_data["format"] == "PNG"


def test_merge_metadata_stringifies_values():
    merged = KnowledgeIngestionService._merge_metadata(
        {"foo": "bar"},
        count=3,
        tags=["one", "two"],
        empty="",
        none_value=None,
    )
    assert merged["foo"] == "bar"
    assert merged["count"] == "3"
    assert merged["tags"] == "one, two"
    assert "empty" not in merged
    assert "none_value" not in merged


def test_semantic_chunking_falls_back_without_chonkie(monkeypatch):
    original_strategy = config.knowledge_chunk_strategy
    monkeypatch.setattr(config, "knowledge_chunk_strategy", "semantic", raising=False)

    original_import = knowledge_ingestion.importlib.import_module

    def fake_import(name, package=None):
        if name == "chonkie":
            raise ImportError("missing chonkie")
        return original_import(name, package)

    monkeypatch.setattr(knowledge_ingestion.importlib, "import_module", fake_import)

    service = KnowledgeIngestionService()
    strategy = service._build_chunking_strategy()

    from agno.knowledge.chunking.recursive import RecursiveChunking

    assert isinstance(strategy, RecursiveChunking)

    monkeypatch.setattr(config, "knowledge_chunk_strategy", original_strategy, raising=False)
