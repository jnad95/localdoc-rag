"""Unit tests for file extraction, validation, deduplication, and deletion."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Settings
from src.ingestion import (
    IngestionError,
    compute_doc_id,
    delete_document,
    extract_pages,
    ingest_bytes,
    validate_upload,
)


def _fake_embed_docs(texts, batch_size=32, model_name=None, progress_cb=None):
    if progress_cb:
        progress_cb(len(texts), len(texts))
    return [[0.1] * 4 for _ in texts]


def _make_store(doc_exists: bool = False) -> MagicMock:
    store = MagicMock()
    store.doc_exists.return_value = doc_exists
    store.bulk_index.side_effect = lambda docs, batch_size=200: len(docs)
    store.delete_doc.return_value = 3
    return store


def test_validate_upload_rejects_bad_extension_and_oversized():
    with pytest.raises(IngestionError, match="Unsupported file type"):
        validate_upload("script.exe", b"hello", 1024)

    with pytest.raises(IngestionError, match="empty"):
        validate_upload("empty.txt", b"", 1024)

    with pytest.raises(IngestionError, match="limit"):
        validate_upload("big.txt", b"x" * 2048, 1024)

    assert validate_upload("../nested/doc.md", b"content", 1024) == "doc.md"


def test_extract_markdown_splits_on_headings():
    md = b"# Intro\nFirst section body.\n\n## Details\nSecond section body.\n"
    pages, warnings = extract_pages("guide.md", md)
    assert warnings == []
    assert len(pages) == 2
    assert all(p.page == 1 for p in pages)
    assert pages[0].text.startswith("# Intro")
    assert pages[1].text.startswith("## Details")


def test_extract_docx_keeps_headings_and_paragraphs():
    from docx import Document

    doc = Document()
    doc.add_heading("Project Overview", level=1)
    doc.add_paragraph("All data stays on the local machine.")
    buf = io.BytesIO()
    doc.save(buf)

    pages, warnings = extract_pages("overview.docx", buf.getvalue())
    assert warnings == []
    assert len(pages) == 1
    assert pages[0].page == 1
    assert "Project Overview" in pages[0].text
    assert "All data stays on the local machine." in pages[0].text


def test_extract_docx_includes_tables_in_document_order():
    from docx import Document

    doc = Document()
    doc.add_heading("Segment Breakdown", level=1)
    table = doc.add_table(rows=2, cols=3)
    for i, text in enumerate(["Segment", "Revenue", "YoY"]):
        table.rows[0].cells[i].text = text
    for i, text in enumerate(["Observability Suite", "$112.5M", "34%"]):
        table.rows[1].cells[i].text = text
    doc.add_paragraph("Guidance follows below.")
    buf = io.BytesIO()
    doc.save(buf)

    pages, warnings = extract_pages("report.docx", buf.getvalue())
    assert warnings == []
    text = pages[0].text
    assert "Segment | Revenue | YoY" in text
    assert "Observability Suite | $112.5M | 34%" in text
    assert text.index("Segment Breakdown") < text.index("Observability Suite") < text.index("Guidance follows")


def test_extract_scanned_pdf_without_tesseract_warns_gracefully():
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)

    with patch("src.ingestion._ocr_available", return_value=False):
        pages, warnings = extract_pages("scan.pdf", buf.getvalue())

    assert len(pages) == 1
    assert any("Tesseract" in w for w in warnings)


def test_extract_corrupt_pdf_raises_ingestion_error():
    with pytest.raises(IngestionError, match="corrupt"):
        extract_pages("broken.pdf", b"%PDF-not-actually-valid")


def test_ingest_bytes_indexes_and_saves_original(tmp_path: Path):
    data = b"LocalDoc keeps everything private on your laptop. " * 4
    settings = Settings(data_dir=tmp_path, embedding_dim=4)
    store = _make_store(doc_exists=False)
    stages: list[str] = []

    result = ingest_bytes(
        filename="notes.txt",
        data=data,
        store=store,
        settings=settings,
        embed_docs_fn=_fake_embed_docs,
        progress_cb=lambda stage, _detail: stages.append(stage),
    )

    assert result.status == "indexed"
    assert result.doc_id == compute_doc_id(data)
    assert result.chunks_created == 1
    assert (tmp_path / result.doc_id / "notes.txt").read_bytes() == data
    assert store.bulk_index.call_count == 1
    indexed_docs = store.bulk_index.call_args.args[0]
    assert indexed_docs[0]["filename"] == "notes.txt"
    assert indexed_docs[0]["page"] == 1
    assert indexed_docs[0]["embedding"] == [0.1] * 4
    assert "extracting" in stages
    assert "chunking" in stages
    assert "embedding" in stages
    assert "indexing" in stages
    assert stages[-1] == "done"


def test_ingest_bytes_deduplicates_identical_file(tmp_path: Path):
    data = b"Duplicate content that should never be re-embedded."
    settings = Settings(data_dir=tmp_path, embedding_dim=4)
    store = _make_store(doc_exists=True)
    embed_mock = MagicMock()

    result = ingest_bytes(
        filename="dup.txt",
        data=data,
        store=store,
        settings=settings,
        embed_docs_fn=embed_mock,
    )

    assert result.status == "duplicate"
    assert result.chunks_created == 0
    embed_mock.assert_not_called()
    store.bulk_index.assert_not_called()


def test_delete_document_removes_index_and_original(tmp_path: Path):
    doc_id = "abc123"
    doc_dir = tmp_path / doc_id
    doc_dir.mkdir(parents=True)
    (doc_dir / "file.txt").write_text("hello")
    store = _make_store()

    deleted = delete_document(doc_id, store, data_dir=tmp_path)

    assert deleted == 3
    store.delete_doc.assert_called_once_with(doc_id)
    assert not doc_dir.exists()
