from pathlib import Path
import fitz  # PyMuPDF
from app.ingestion import parse_pdf, DocumentChunker
from app.models.schemas import ChunkingStrategy
import pytest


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


def test_dataset_parser_handles_windows_encoding_and_semicolons(tmp_path):
    from app.ingestion.dataset_parser import load_dataset_dataframe

    latin = tmp_path / "excel.csv"
    latin.write_bytes("question,answer\ncaf\xe9 hours?,Open 9am\n".encode("cp1252"))
    df, _ = load_dataset_dataframe(latin)
    assert df.iloc[0]["question"] == "café hours?"

    semi = tmp_path / "semi.csv"
    semi.write_text("question;answer\nparking fee?;50 dollars\n")
    df, _ = load_dataset_dataframe(semi)
    assert list(df.columns) == ["question", "answer"]


@pytest.mark.parametrize("name,content,message", [
    ("empty.csv", b"", "empty"),
    ("header_only.csv", b"a,b\n", "empty"),
    ("broken.json", b'{"a": ', "Invalid JSON"),
    ("scalars.json", b"[1, 2, 3]", "list of objects"),
    ("empty.json", b"[]", "empty"),
])
def test_dataset_parser_rejects_bad_files_with_readable_message(tmp_path, name, content, message):
    from app.ingestion.dataset_parser import load_dataset_dataframe

    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(ValueError, match=message):
        load_dataset_dataframe(path)


def test_pdf_parser_rejects_corrupt_empty_and_textless_pdfs(tmp_path):
    import fitz
    from app.ingestion.pdf_parser import parse_pdf

    (tmp_path / "zero.pdf").write_bytes(b"")
    (tmp_path / "fake.pdf").write_bytes(b"not a pdf")
    doc = fitz.open(); doc.new_page(); doc.save(str(tmp_path / "scan.pdf")); doc.close()

    for name, message in [("zero.pdf", "empty"), ("fake.pdf", "not a valid PDF"), ("scan.pdf", "No extractable text")]:
        with pytest.raises(ValueError, match=message):
            parse_pdf(tmp_path / name)


def test_json_dataset_loads_the_same_rows_as_the_cleaned_csv():
    from app.ingestion import load_dataset_dataframe

    datasets = Path(__file__).resolve().parents[2] / "data" / "datasets"
    csv_df, csv_stats = load_dataset_dataframe(datasets / "university_faq.csv")
    json_df, json_stats = load_dataset_dataframe(datasets / "university_faq.json")
    assert csv_stats["clean_rows"] == json_stats["clean_rows"] == 35
    assert list(csv_df["id"]) == list(json_df["id"])
    assert list(csv_df["answer"]) == list(json_df["answer"])


def test_second_dataset_with_a_different_shape_loads_and_cleans():
    """campus_store.json: a JSON product catalogue (no question/answer columns),
    wrapped as {"records": [...]}, with one empty row and one duplicate."""
    from app.ingestion import parse_dataset

    path = Path(__file__).resolve().parents[2] / "data" / "datasets" / "campus_store.json"
    chunks, stats, _ = parse_dataset("store", path, display_name="campus_store.json")
    assert (stats["raw_rows"], stats["dropped_missing"], stats["dropped_duplicates"], stats["clean_rows"]) == (22, 1, 1, 20)
    laptop = next(c for c in chunks if c.row_data["sku"] == "CS-101")
    assert "Price Usd: 649\n" in laptop.text  # JSON numbers keep their written form, not 649.0
    assert "10-hour battery" in laptop.text
