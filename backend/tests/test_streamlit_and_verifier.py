"""Regression tests for two issues found in the audit:
1. Streamlit visitors used to share one vector index (one upload changed everyone's answers).
2. The answer verifier accepted fake citations, uncited answers and fake numbers."""
from pathlib import Path

import pytest

from app.models.schemas import Citation, DocumentChunk
from app.rag.answer_verifier import AnswerVerifier

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_CSV = ROOT / "data" / "datasets" / "university_faq.csv"


# ---------------------------------------------------------------- isolation
def test_two_streamlit_sessions_get_separate_indexes():
    from streamlit.testing.v1 import AppTest

    a = AppTest.from_file(str(ROOT / "backend" / "streamlit_app.py"), default_timeout=240).run()
    b = AppTest.from_file(str(ROOT / "backend" / "streamlit_app.py"), default_timeout=240).run()
    assert not a.exception and not b.exception
    assert a.session_state.collection_name != b.session_state.collection_name


def test_indexing_one_session_does_not_touch_another(tmp_path):
    import chromadb
    from app.retrieval import BM25SearchEngine, VectorStore
    from app.retrieval.vector_store import LocalEmbedder
    import streamlit_app

    client, embedder = chromadb.EphemeralClient(), LocalEmbedder()
    store_a = VectorStore(client=client, collection_name="test_session_a", embedder=embedder)
    store_b = VectorStore(client=client, collection_name="test_session_b", embedder=embedder)
    streamlit_app.index_source_file(SAMPLE_CSV, "university_faq.csv", "doc_a", store_a, BM25SearchEngine())

    other = tmp_path / "products.csv"
    other.write_text("id,question,answer\nP-1,What is the X200 warranty?,3 years.\n")
    streamlit_app.index_source_file(other, "products.csv", "doc_b", store_b, BM25SearchEngine())

    hits_a = store_a.search("What are the library hours?", top_k=3)
    assert hits_a and all(h.document_name == "university_faq.csv" for h in hits_a)
    assert all(h.document_name == "products.csv" for h in store_b.search("library hours", top_k=3))
    store_a.drop(); store_b.drop()


# ---------------------------------------------------------------- verifier
TEXT = ("Annual tuition for B.Tech programs is $6,200 per academic year for domestic students "
        "and $9,800 for international students. Attendance must be at least 75 %.")
CHUNK = DocumentChunk(chunk_id="c1", document_id="d", document_name="faq.csv", page_number=6, text=TEXT, char_count=len(TEXT))
CITES = [Citation(citation_id=1, document_id="d", document_name="faq.csv", page_number=6, snippet=TEXT)]


@pytest.mark.parametrize("answer,grounded,status", [
    ("Tuition is $6,200 per year [1].", True, "Fully Supported"),
    ("Tuition is $6,200 per year【1†L1-L3】.", True, "Fully Supported"),
    ("You need at least 75% attendance [1].", True, "Fully Supported"),
    ("Tuition is $6,200 per year [7].", False, "Rejected (Invalid Citation)"),
    ("Tuition is $6,200 per year.", False, "Rejected (No Citation)"),
    ("Tuition is $2,200 per year [1].", True, "Partially Supported (Numeric Discrepancy)"),
    ("Over 4 years that is $24,800 [1].", True, "Partially Supported (Numeric Discrepancy)"),
])
def test_verifier_catches_fake_citations_and_numbers(answer, grounded, status):
    result = AnswerVerifier().verify_answer("tuition?", answer, [CHUNK], CITES)
    assert result["grounded"] is grounded
    assert result["status"] == status


def test_verifier_compares_whole_numbers():
    # "$2,200" used to pass because "2" and "200" each appeared somewhere in the evidence.
    text = "Late fee is $50 within 2 days; the application fee is 200 rupees."
    chunk = DocumentChunk(chunk_id="c", document_id="d", document_name="f", page_number=1, text=text, char_count=len(text))
    cite = [Citation(citation_id=1, document_id="d", document_name="f", page_number=1, snippet=text)]
    result = AnswerVerifier().verify_answer("fee?", "The fee is $2,200 [1].", [chunk], cite)
    assert result["status"].startswith("Partially Supported") and "2200" in result["unsupported_elements"]
