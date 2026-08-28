import pytest
from pathlib import Path
import fitz  # PyMuPDF
from app.ingestion import parse_pdf, DocumentChunker
from app.models.schemas import ChunkingStrategy


def _create_test_pdf(pdf_path: Path, pages: int = 4):
    """Create a minimal synthetic PDF with known content for testing."""
    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_text(
            (72, 72),
            f"TEST DOCUMENT — Page {i + 1}\n\nThis is synthetic test content for page {i + 1}.\n"
            f"Section {i + 1}: Sample text used only in unit tests.\n"
            f"The quick brown fox jumps over the lazy dog. Page {i + 1}.",
            fontsize=12,
        )
    doc.save(str(pdf_path))
    doc.close()


def test_sample_pdf_generation_and_parsing(tmp_path):
    pdf_path = tmp_path / "test_sample.pdf"
    _create_test_pdf(pdf_path)

    assert pdf_path.exists()

    parsed = parse_pdf(pdf_path)
    assert parsed.total_pages >= 4
    assert "TEST DOCUMENT" in parsed.pages[0].text
    assert parsed.pages[0].page_number == 1


def test_chunker_preserves_page_numbers(tmp_path):
    pdf_path = tmp_path / "test_sample.pdf"
    _create_test_pdf(pdf_path)
    parsed = parse_pdf(pdf_path)

    chunker = DocumentChunker(chunk_size=400, chunk_overlap=50)
    chunks = chunker.chunk_document("doc_123", parsed, ChunkingStrategy.FIXED_SIZE)

    assert len(chunks) > 0
    for chunk in chunks:
        assert chunk.document_id == "doc_123"
        assert chunk.page_number >= 1
        assert chunk.page_number <= parsed.total_pages
        assert len(chunk.text) > 0
