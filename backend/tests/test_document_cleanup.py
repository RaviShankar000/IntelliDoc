import pytest
import datetime
from pathlib import Path
from app.config import settings
from app.models.schemas import DocumentMetadata, DocumentChunk, ChatRequest, RetrievalMode, ChunkingStrategy
from app.api.routes_documents import DOCUMENT_REGISTRY, CHUNK_REGISTRY, vector_store, bm25_engine
from app.api.routes_chat import handle_chat_request
from app.services.cleanup_service import DocumentCleanupManager, parse_iso_datetime

@pytest.fixture(autouse=True)
def cleanup_test_state():
    """Ensure clean registry and vector store state before and after each test."""
    DOCUMENT_REGISTRY.clear()
    CHUNK_REGISTRY.clear()
    vector_store.clear_all()
    bm25_engine.index_chunks([])
    yield
    DOCUMENT_REGISTRY.clear()
    CHUNK_REGISTRY.clear()
    vector_store.clear_all()
    bm25_engine.index_chunks([])

def create_mock_document(
    doc_id: str,
    name: str,
    text: str,
    uploaded_at: datetime.datetime,
    last_used_at: datetime.datetime = None,
    page_number: int = 1
) -> DocumentMetadata:
    """Helper to populate document registry and indexes."""
    meta = DocumentMetadata(
        id=doc_id,
        filename=name,
        original_name=name,
        file_path=str(settings.UPLOAD_DIR / f"{doc_id}_{name}"),
        file_size_bytes=1024,
        total_pages=1,
        chunk_count=1,
        uploaded_at=uploaded_at.isoformat(),
        last_used_at=last_used_at.isoformat() if last_used_at else None,
        upload_timestamp=uploaded_at.strftime("%Y-%m-%d %H:%M:%S"),
        indexed=True,
        chunking_strategy=ChunkingStrategy.FIXED_SIZE,
        sample_document=False
    )
    chunk = DocumentChunk(
        chunk_id=f"{doc_id}_c1",
        document_id=doc_id,
        document_name=name,
        page_number=page_number,
        text=text,
        section_heading="Test Section",
        char_count=len(text)
    )
    DOCUMENT_REGISTRY[doc_id] = meta
    CHUNK_REGISTRY[doc_id] = [chunk]
    vector_store.add_chunks([chunk])
    
    all_chunks = []
    for clist in CHUNK_REGISTRY.values():
        all_chunks.extend(clist)
    bm25_engine.index_chunks(all_chunks)
    
    # Create fake physical file
    Path(meta.file_path).touch()
    return meta

def test_1_upload_document_metadata():
    """TEST 1: Upload document -> uploaded_at exists, last_used_at is NULL, default TTL is 600s."""
    assert settings.DOCUMENT_TTL_SECONDS == 600
    t0 = datetime.datetime(2026, 8, 28, 10, 0, 0, tzinfo=datetime.timezone.utc)
    meta = create_mock_document("doc_1", "test.pdf", "Sample text", uploaded_at=t0)
    
    assert meta.uploaded_at is not None
    assert meta.last_used_at is None
    assert DOCUMENT_REGISTRY["doc_1"].last_used_at is None

def test_2_never_used_document_expiration_600s():
    """TEST 2: Never-used document -> simulate time > 600s -> document is deleted."""
    mgr = DocumentCleanupManager()
    t0 = datetime.datetime(2026, 8, 28, 10, 0, 0, tzinfo=datetime.timezone.utc)
    meta = create_mock_document("doc_exp", "expired.pdf", "Text in expired document", uploaded_at=t0)
    
    # At T0 + 300s (5 minutes): document should still exist
    t_300 = t0 + datetime.timedelta(seconds=300)
    deleted = mgr.check_and_cleanup_expired(now=t_300, ttl_seconds=600)
    assert len(deleted) == 0
    assert "doc_exp" in DOCUMENT_REGISTRY
    assert Path(meta.file_path).exists()
    
    # At T0 + 601s (10 minutes + 1s): document should be expired and deleted
    t_601 = t0 + datetime.timedelta(seconds=601)
    deleted = mgr.check_and_cleanup_expired(now=t_601, ttl_seconds=600)
    assert "doc_exp" in deleted
    assert "doc_exp" not in DOCUMENT_REGISTRY
    assert "doc_exp" not in CHUNK_REGISTRY
    assert not Path(meta.file_path).exists()
    assert vector_store.get_document_chunks("doc_exp") == []

def test_3_document_used_updates_last_used_at():
    """TEST 3: Document is used in successful retrieval -> last_used_at is updated."""
    t0 = datetime.datetime(2026, 8, 28, 10, 0, 0, tzinfo=datetime.timezone.utc)
    create_mock_document(
        "doc_cv",
        "CV_template.pdf",
        "Projects: Built AI Trip Planner with LangGraph and FastAPI.",
        uploaded_at=t0
    )
    
    assert DOCUMENT_REGISTRY["doc_cv"].last_used_at is None
    
    resp = handle_chat_request(ChatRequest(
        query="What projects are mentioned in CV_template.pdf?",
        document_ids=["doc_cv"],
        user_scoped=True
    ))
    
    assert len(resp.retrieved_chunks) > 0
    assert DOCUMENT_REGISTRY["doc_cv"].last_used_at is not None
    used_dt = parse_iso_datetime(DOCUMENT_REGISTRY["doc_cv"].last_used_at)
    assert used_dt is not None

def test_4_used_document_survives_past_upload_ttl_600s():
    """TEST 4: Upload at 10:00:00, use at 10:08:00 (480s) -> at 10:12:00 (720s from upload, 240s from use) document still exists."""
    mgr = DocumentCleanupManager()
    t0 = datetime.datetime(2026, 8, 28, 10, 0, 0, tzinfo=datetime.timezone.utc)
    create_mock_document("doc_live", "active.pdf", "Sample active document content", uploaded_at=t0)
    
    # Used at 10:08:00 (480s)
    t_used = t0 + datetime.timedelta(seconds=480)
    mgr.record_document_usage(["doc_live"], timestamp=t_used)
    
    # At 10:12:00 (720s from upload, but only 240s from last use)
    t_check = t0 + datetime.timedelta(seconds=720)
    deleted = mgr.check_and_cleanup_expired(now=t_check, ttl_seconds=600)
    assert len(deleted) == 0
    assert "doc_live" in DOCUMENT_REGISTRY

def test_5_document_expires_600s_after_last_use():
    """TEST 5: Used at 10:08:00 (480s) -> at 10:18:01 (1081s total, 601s after last use) document is deleted."""
    mgr = DocumentCleanupManager()
    t0 = datetime.datetime(2026, 8, 28, 10, 0, 0, tzinfo=datetime.timezone.utc)
    create_mock_document("doc_live", "active.pdf", "Sample active content", uploaded_at=t0)
    
    t_used = t0 + datetime.timedelta(seconds=480)
    mgr.record_document_usage(["doc_live"], timestamp=t_used)
    
    t_exp = t_used + datetime.timedelta(seconds=601)
    deleted = mgr.check_and_cleanup_expired(now=t_exp, ttl_seconds=600)
    assert "doc_live" in deleted
    assert "doc_live" not in DOCUMENT_REGISTRY

def test_6_repeated_usage_refreshes_ttl_600s():
    """TEST 6: Repeated usage at 5m, 12m, 19m refreshes 10-minute TTL."""
    mgr = DocumentCleanupManager()
    t0 = datetime.datetime(2026, 8, 28, 10, 0, 0, tzinfo=datetime.timezone.utc)
    create_mock_document("doc_multi", "multi.pdf", "Multi-use text", uploaded_at=t0)
    
    # Use at 5m (300s)
    t1 = t0 + datetime.timedelta(seconds=300)
    mgr.record_document_usage(["doc_multi"], timestamp=t1)
    
    # Use at 12m (720s)
    t2 = t0 + datetime.timedelta(seconds=720)
    mgr.record_document_usage(["doc_multi"], timestamp=t2)
    
    # Use at 19m (1140s)
    t3 = t0 + datetime.timedelta(seconds=1140)
    mgr.record_document_usage(["doc_multi"], timestamp=t3)
    
    # At 25m (1500s from start, 360s from last use) -> KEEP
    t_check = t0 + datetime.timedelta(seconds=1500)
    deleted = mgr.check_and_cleanup_expired(now=t_check, ttl_seconds=600)
    assert len(deleted) == 0
    assert "doc_multi" in DOCUMENT_REGISTRY
    
    # At 29m + 1s (1741s total, 601s from last use at 1140s) -> DELETE
    t_final = t3 + datetime.timedelta(seconds=601)
    deleted = mgr.check_and_cleanup_expired(now=t_final, ttl_seconds=600)
    assert "doc_multi" in deleted
    assert "doc_multi" not in DOCUMENT_REGISTRY

def test_7_multiple_documents_independent_ttl():
    """TEST 7: A, B, C uploaded together; only B used -> A and C expire, B remains."""
    mgr = DocumentCleanupManager()
    t0 = datetime.datetime(2026, 8, 28, 10, 0, 0, tzinfo=datetime.timezone.utc)
    create_mock_document("doc_a", "A.pdf", "Content A", uploaded_at=t0)
    create_mock_document("doc_b", "B.pdf", "Content B", uploaded_at=t0)
    create_mock_document("doc_c", "C.pdf", "Content C", uploaded_at=t0)
    
    # Use only B at 10:00:40
    t_used_b = t0 + datetime.timedelta(seconds=40)
    mgr.record_document_usage(["doc_b"], timestamp=t_used_b)
    
    # At 10:01:10 (70s from upload, 30s from B usage)
    t_check = t0 + datetime.timedelta(seconds=70)
    deleted = mgr.check_and_cleanup_expired(now=t_check, ttl_seconds=60)
    
    assert "doc_a" in deleted
    assert "doc_c" in deleted
    assert "doc_b" not in deleted
    assert "doc_b" in DOCUMENT_REGISTRY
    assert "doc_a" not in DOCUMENT_REGISTRY
    assert "doc_c" not in DOCUMENT_REGISTRY

def test_8_candidate_only_retrieval_does_not_update_last_used_at():
    """TEST 8: Rejected candidates do not update last_used_at when final context is 0."""
    t0 = datetime.datetime(2026, 8, 28, 10, 0, 0, tzinfo=datetime.timezone.utc)
    create_mock_document(
        "doc_irrel",
        "Company_Report.pdf",
        "Revenue in Q3 2025 was 100 million dollars.",
        uploaded_at=t0
    )
    
    # Ask completely unrelated query that gets rejected by relevance gate
    resp = handle_chat_request(ChatRequest(
        query="Who was the first president of India?",
        retrieval_mode=RetrievalMode.ADVANCED_RAG
    ))
    
    assert resp.grounding_status == "Insufficient Evidence"
    assert len(resp.retrieved_chunks) == 0
    assert DOCUMENT_REGISTRY["doc_irrel"].last_used_at is None

def test_9_document_scoping_preserved():
    """TEST 9: Document scoping continues to filter accurately."""
    t0 = datetime.datetime(2026, 8, 28, 10, 0, 0, tzinfo=datetime.timezone.utc)
    create_mock_document("doc_a", "DocA.pdf", "Revenue in 2024 was 50 million.", uploaded_at=t0)
    create_mock_document("doc_b", "DocB.pdf", "Engineering project details in Python.", uploaded_at=t0)
    
    resp = handle_chat_request(ChatRequest(
        query="What was the revenue from DocA.pdf?",
        document_ids=["doc_a"],
        user_scoped=True
    ))
    
    assert len(resp.retrieved_chunks) > 0
    assert all(c.document_id == "doc_a" for c in resp.retrieved_chunks)
    assert DOCUMENT_REGISTRY["doc_a"].last_used_at is not None
    assert DOCUMENT_REGISTRY["doc_b"].last_used_at is None

def test_10_grounding_and_insufficient_evidence():
    """TEST 10: Hallucination protection remains strict with Insufficient Evidence."""
    t0 = datetime.datetime(2026, 8, 28, 10, 0, 0, tzinfo=datetime.timezone.utc)
    create_mock_document("doc_spec", "Spec.pdf", "Technical specifications for network protocol.", uploaded_at=t0)
    
    resp = handle_chat_request(ChatRequest(
        query="Who won the 1998 World Cup?",
        retrieval_mode=RetrievalMode.ADVANCED_RAG
    ))
    
    assert resp.grounding_status == "Insufficient Evidence"
    assert len(resp.retrieved_chunks) == 0
    assert len(resp.citations) == 0

def test_11_citation_preservation():
    """TEST 11: Citations preserve document name and page number."""
    t0 = datetime.datetime(2026, 8, 28, 10, 0, 0, tzinfo=datetime.timezone.utc)
    create_mock_document("doc_rep", "Annual_Report.pdf", "ACME Q3 2025 revenue was 126.4 million dollars.", uploaded_at=t0, page_number=2)
    
    resp = handle_chat_request(ChatRequest(
        query="What was the Q3 revenue in Annual_Report.pdf?",
        document_ids=["doc_rep"],
        user_scoped=True
    ))
    
    assert len(resp.citations) >= 1
    assert resp.citations[0].document_name == "Annual_Report.pdf"
    assert resp.citations[0].page_number == 2

def test_12_chromadb_isolation():
    """TEST 12: Deleting document A removes its chunks while preserving document B."""
    mgr = DocumentCleanupManager()
    t0 = datetime.datetime(2026, 8, 28, 10, 0, 0, tzinfo=datetime.timezone.utc)
    create_mock_document("doc_iso_a", "DocA.pdf", "Content of doc A", uploaded_at=t0)
    create_mock_document("doc_iso_b", "DocB.pdf", "Content of doc B", uploaded_at=t0)
    
    # Delete A
    mgr.delete_document_by_id("doc_iso_a")
    
    assert "doc_iso_a" not in DOCUMENT_REGISTRY
    assert vector_store.get_document_chunks("doc_iso_a") == []
    
    assert "doc_iso_b" in DOCUMENT_REGISTRY
    assert len(vector_store.get_document_chunks("doc_iso_b")) == 1

def test_13_cleanup_worker_lifecycle():
    """TEST 13: Cleanup worker starts and stops cleanly."""
    mgr = DocumentCleanupManager()
    mgr.start_worker()
    assert mgr._is_running is True
    mgr.stop_worker()
    assert mgr._is_running is False
