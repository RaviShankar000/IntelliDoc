import pytest
import fitz  # PyMuPDF
from pathlib import Path
from app.ingestion import parse_pdf, DocumentChunker, ParsedDocument
from app.models.schemas import ChunkingStrategy, ChatRequest, RetrievalMode
from app.retrieval import VectorStore, BM25SearchEngine, reciprocal_rank_fusion, ContextCompressor
from app.reranking import Reranker
from app.rag import QueryTransformer, AnswerVerifier, RAGPipeline
from app.agents import AgenticRAGGraph
from app.pageindex import StructureAwareRetriever
from app.rlm import RLMContextExplorer

@pytest.fixture(scope="module")
def golden_pdf_path(tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("golden_data")
    pdf_path = tmp_dir / "ACME_TEST.pdf"

    doc = fitz.open()

    pages = [
        ("SECTION 1: COMPANY OVERVIEW", "ACME Corporation was founded in 2010 by Founder Ravi. The company operates globally."),
        ("SECTION 2: Q1 FINANCIALS", "ACME revenue in Q1 2025 was $100 million. Early SaaS contract renewals drove initial performance."),
        ("SECTION 3: Q3 FINANCIALS", "ACME revenue in Q3 2025 was $150 million. The company increased revenue because of international expansion."),
        ("SECTION 4: TECHNICAL SPECIFICATIONS", "System diagnostic error code ERR-404-AUTH indicates security gateway authentication token timeout.")
    ]

    for title, content in pages:
        page = doc.new_page(width=612, height=792)
        rect_t = fitz.Rect(50, 50, 562, 90)
        page.insert_textbox(rect_t, title, fontsize=14, fontname="helvetica-bold")
        rect_c = fitz.Rect(50, 100, 562, 700)
        page.insert_textbox(rect_c, content, fontsize=11, fontname="helvetica")

    doc.save(str(pdf_path))
    doc.close()
    return pdf_path

def test_golden_pdf_ingestion_and_page_preservation(golden_pdf_path):
    parsed = parse_pdf(golden_pdf_path)
    assert parsed.total_pages == 4
    assert parsed.pages[0].page_number == 1
    assert parsed.pages[1].page_number == 2
    assert parsed.pages[2].page_number == 3
    assert parsed.pages[3].page_number == 4

    chunker = DocumentChunker(chunk_size=300, chunk_overlap=50)
    chunks = chunker.chunk_document("doc_golden", parsed, ChunkingStrategy.FIXED_SIZE)

    assert len(chunks) >= 4
    # Verify Page Metadata Preservation
    pages_found = {c.page_number for c in chunks}
    assert pages_found == {1, 2, 3, 4}

    # Page 3 must contain Q3 revenue of $150 million
    page3_chunks = [c for c in chunks if c.page_number == 3]
    assert len(page3_chunks) > 0
    assert "$150 million" in page3_chunks[0].text

def test_bm25_exact_keyword_lookup(golden_pdf_path):
    parsed = parse_pdf(golden_pdf_path)
    chunker = DocumentChunker(chunk_size=300, chunk_overlap=50)
    chunks = chunker.chunk_document("doc_golden", parsed, ChunkingStrategy.FIXED_SIZE)

    bm25 = BM25SearchEngine()
    bm25.index_chunks(chunks)

    results = bm25.search("ERR-404-AUTH", top_k=3)
    assert len(results) > 0
    assert results[0].page_number == 4
    assert "ERR-404-AUTH" in results[0].text

def test_vector_search_semantic_matching(golden_pdf_path):
    parsed = parse_pdf(golden_pdf_path)
    chunker = DocumentChunker(chunk_size=300, chunk_overlap=50)
    chunks = chunker.chunk_document("doc_golden", parsed, ChunkingStrategy.FIXED_SIZE)

    vector_store = VectorStore()
    vector_store.add_chunks(chunks)

    results = vector_store.search("What was ACME's third quarter revenue?", top_k=3, document_ids=["doc_golden"])
    assert len(results) > 0
    assert results[0].page_number == 3
    assert "$150 million" in results[0].text

def test_hallucination_control_unknown_year(golden_pdf_path):
    parsed = parse_pdf(golden_pdf_path)
    chunker = DocumentChunker(chunk_size=300, chunk_overlap=50)
    chunks = chunker.chunk_document("doc_golden", parsed, ChunkingStrategy.FIXED_SIZE)

    vector_store = VectorStore()
    vector_store.add_chunks(chunks)
    bm25 = BM25SearchEngine()
    bm25.index_chunks(chunks)

    pipeline = RAGPipeline(vector_store, bm25)
    req = ChatRequest(query="What was ACME's revenue in 2017?", retrieval_mode=RetrievalMode.ADVANCED_RAG)
    res = pipeline.run_advanced_rag(req)

    # Must NOT hallucinate a 2017 revenue figure!
    ans = res.answer.lower()
    assert "could not find" in ans or "do not provide enough information" in ans or "not contain" in ans or "couldn't find" in ans or "no information" in ans

def test_citation_page_accuracy(golden_pdf_path):
    parsed = parse_pdf(golden_pdf_path)
    chunker = DocumentChunker(chunk_size=300, chunk_overlap=50)
    chunks = chunker.chunk_document("doc_golden", parsed, ChunkingStrategy.FIXED_SIZE)

    vector_store = VectorStore()
    vector_store.add_chunks(chunks)
    bm25 = BM25SearchEngine()
    bm25.index_chunks(chunks)

    pipeline = RAGPipeline(vector_store, bm25)
    req = ChatRequest(query="What was ACME's Q3 2025 revenue?", retrieval_mode=RetrievalMode.ADVANCED_RAG)
    res = pipeline.run_advanced_rag(req)

    assert len(res.citations) > 0
    # Top citation MUST point to Page 3
    assert res.citations[0].page_number == 3
    assert "$150 million" in res.citations[0].snippet

def test_document_scoped_retrieval():
    from app.api.routes_chat import resolve_document_filter
    from app.api.routes_documents import DOCUMENT_REGISTRY
    from app.models.schemas import DocumentMetadata, ChunkingStrategy
    
    # Mock registry
    DOCUMENT_REGISTRY["doc_acme_spec"] = DocumentMetadata(
        id="doc_acme_spec", filename="Acme_Corp_2025_Annual_Report.pdf",
        original_name="Acme_Corp_2025_Annual_Report.pdf", file_path="fake1.pdf",
        file_size_bytes=100, total_pages=1, chunk_count=1, upload_timestamp="2026-08-28"
    )
    DOCUMENT_REGISTRY["doc_mentor_spec"] = DocumentMetadata(
        id="doc_mentor_spec", filename="AI_NATIVE_MENTOR.pdf",
        original_name="AI_NATIVE_MENTOR.pdf", file_path="fake2.pdf",
        file_size_bytes=100, total_pages=1, chunk_count=1, upload_timestamp="2026-08-28"
    )
    
    # 1. Resolve filter from query string
    resolved = resolve_document_filter("What are the skills mentioned in AI Native Mentor PDF?", DOCUMENT_REGISTRY)
    assert "doc_mentor_spec" in resolved
    assert "doc_acme_spec" not in resolved

def test_citation_document_matches_query_document():
    from app.rag.answer_verifier import AnswerVerifier
    from app.models.schemas import DocumentChunk, Citation
    
    verifier = AnswerVerifier()
    chunk_correct = DocumentChunk(chunk_id="c1", document_id="doc_mentor_spec", document_name="AI_NATIVE_MENTOR.pdf", page_number=1, text="Programming languages: Python, C++", char_count=30)
    chunk_wrong = DocumentChunk(chunk_id="c2", document_id="doc_acme_spec", document_name="Acme_Corp_2025_Annual_Report.pdf", page_number=1, text="ACME 2025 revenue was $485.5 million", char_count=30)
    
    citation_correct = Citation(citation_id=1, document_id="doc_mentor_spec", document_name="AI_NATIVE_MENTOR.pdf", page_number=1, snippet="Python, C++")
    citation_wrong = Citation(citation_id=2, document_id="doc_acme_spec", document_name="Acme_Corp_2025_Annual_Report.pdf", page_number=1, snippet="ACME revenue")
    
    # Verify correct document: fully supported
    res_correct = verifier.verify_answer(
        query="Skills in AI Native Mentor",
        answer="The programming languages mentioned are Python and C++ [1].",
        retrieved_chunks=[chunk_correct],
        citations=[citation_correct],
        requested_document_ids=["doc_mentor_spec"]
    )
    assert res_correct["grounded"] is True
    
    # Verify contaminated document: rejected
    res_wrong = verifier.verify_answer(
        query="Skills in AI Native Mentor",
        answer="The programming languages mentioned are Python and C++ [1].",
        retrieved_chunks=[chunk_correct, chunk_wrong],
        citations=[citation_correct, citation_wrong],
        requested_document_ids=["doc_mentor_spec"]
    )
    assert res_wrong["grounded"] is False
    assert "Contaminated" in res_wrong["status"]

def test_no_cross_document_hallucination():
    from app.rag.answer_verifier import AnswerVerifier
    from app.models.schemas import DocumentChunk
    
    verifier = AnswerVerifier()
    chunk_acme = DocumentChunk(chunk_id="c1", document_id="doc_acme_spec", document_name="Acme_Corp_2025_Annual_Report.pdf", page_number=1, text="ACME Q3 revenue was $150 million.", char_count=30)
    
    res = verifier.verify_answer(
        query="What was AI Native Mentor revenue?",
        answer="AI Native Mentor revenue was $150 million.",
        retrieved_chunks=[chunk_acme],
        citations=[],
        requested_document_ids=["doc_mentor_spec"]
    )
    assert res["grounded"] is False

def test_document_resolution():
    from app.api.routes_chat import resolve_document_filter
    from app.api.routes_documents import DOCUMENT_REGISTRY
    from app.models.schemas import DocumentMetadata
    
    DOCUMENT_REGISTRY["doc_24_25"] = DocumentMetadata(
        id="doc_24_25", filename="2024-25.pdf",
        original_name="2024-25.pdf", file_path="fake3.pdf",
        file_size_bytes=100, total_pages=1, chunk_count=1, upload_timestamp="2026-08-28"
    )
    
    resolved = resolve_document_filter("tell about the attendance policy from 2024-25 pdf", DOCUMENT_REGISTRY)
    assert "doc_24_25" in resolved

def test_document_scoped_vector_search():
    from app.retrieval.vector_store import VectorStore
    from app.models.schemas import DocumentChunk
    
    vector_store = VectorStore()
    chunk1 = DocumentChunk(chunk_id="c1", document_id="doc_acme", document_name="acme.pdf", page_number=1, text="ACME Corporation founded in 2010.", char_count=30)
    chunk2 = DocumentChunk(chunk_id="c2", document_id="doc_mentor", document_name="mentor.pdf", page_number=1, text="AI Native Mentor skills are Python.", char_count=30)
    
    vector_store.add_chunks([chunk1, chunk2])
    
    res = vector_store.search("ACME", top_k=2, document_ids=["doc_acme"])
    assert len(res) == 1
    assert res[0].document_id == "doc_acme"

def test_document_scoped_bm25():
    from app.retrieval.bm25_search import BM25SearchEngine
    from app.models.schemas import DocumentChunk
    
    bm25 = BM25SearchEngine()
    chunk1 = DocumentChunk(chunk_id="c1", document_id="doc_acme", document_name="acme.pdf", page_number=1, text="ACME Corporation founded in 2010.", char_count=30)
    chunk2 = DocumentChunk(chunk_id="c2", document_id="doc_mentor", document_name="mentor.pdf", page_number=1, text="AI Native Mentor skills are Python.", char_count=30)
    
    bm25.index_chunks([chunk1, chunk2])
    
    res = bm25.search("ACME", top_k=2, document_ids=["doc_acme"])
    assert len(res) == 1
    assert res[0].document_id == "doc_acme"

def test_document_scoped_rrf():
    from app.retrieval.hybrid_rrf import reciprocal_rank_fusion
    from app.models.schemas import DocumentChunk
    
    chunk1 = DocumentChunk(chunk_id="c1", document_id="doc_acme", document_name="acme.pdf", page_number=1, text="ACME Corporation", char_count=30)
    chunk2 = DocumentChunk(chunk_id="c2", document_id="doc_mentor", document_name="mentor.pdf", page_number=1, text="AI Native Mentor", char_count=30)
    
    res = reciprocal_rank_fusion([chunk1], [chunk1], requested_document_ids=["doc_acme"])
    assert len(res) == 1
    
    import pytest
    from app.retrieval.hybrid_rrf import DocumentScopeError
    with pytest.raises(DocumentScopeError):
        reciprocal_rank_fusion([chunk1, chunk2], [chunk1, chunk2], requested_document_ids=["doc_acme"])

def test_document_scoped_reranking():
    from app.reranking.reranker import Reranker
    from app.models.schemas import DocumentChunk
    
    reranker = Reranker()
    chunk1 = DocumentChunk(chunk_id="c1", document_id="doc_acme", document_name="acme.pdf", page_number=1, text="ACME Corporation", char_count=30)
    chunk2 = DocumentChunk(chunk_id="c2", document_id="doc_mentor", document_name="mentor.pdf", page_number=1, text="AI Native Mentor", char_count=30)
    
    res = reranker.rerank("ACME", [chunk1, chunk2], top_k=2)
    assert res[0].document_id in ["doc_acme", "doc_mentor"]

def test_no_cross_document_contamination():
    from app.rag.answer_verifier import AnswerVerifier
    from app.models.schemas import DocumentChunk, Citation
    
    verifier = AnswerVerifier()
    chunk1 = DocumentChunk(chunk_id="c1", document_id="doc_mentor", document_name="mentor.pdf", page_number=1, text="AI Native Mentor", char_count=30)
    chunk2 = DocumentChunk(chunk_id="c2", document_id="doc_acme", document_name="acme.pdf", page_number=1, text="ACME Corp", char_count=30)
    
    citation1 = Citation(citation_id=1, document_id="doc_mentor", document_name="mentor.pdf", page_number=1, snippet="AI Native Mentor")
    citation2 = Citation(citation_id=2, document_id="doc_acme", document_name="acme.pdf", page_number=1, snippet="ACME Corp")
    
    res = verifier.verify_answer(
        query="What is in mentor?",
        answer="It is AI Native Mentor [1] and also Acme [2].",
        retrieved_chunks=[chunk1, chunk2],
        citations=[citation1, citation2],
        requested_document_ids=["doc_mentor"]
    )
    assert res["grounded"] is False
    assert "Contaminated" in res["status"]

def test_citation_document_matches_requested_document():
    from app.rag.answer_verifier import AnswerVerifier
    from app.models.schemas import DocumentChunk, Citation
    
    verifier = AnswerVerifier()
    chunk = DocumentChunk(chunk_id="c1", document_id="doc_mentor", document_name="mentor.pdf", page_number=1, text="AI Native Mentor", char_count=30)
    citation = Citation(citation_id=1, document_id="doc_acme", document_name="acme.pdf", page_number=1, snippet="ACME Corp")
    
    res = verifier.verify_answer(
        query="What is in mentor?",
        answer="It is AI Native Mentor [1].",
        retrieved_chunks=[chunk],
        citations=[citation],
        requested_document_ids=["doc_mentor"]
    )
    assert res["grounded"] is False
    assert "Contaminated" in res["status"]

def test_insufficient_evidence_for_wrong_document():
    from app.rag.answer_verifier import AnswerVerifier
    from app.models.schemas import DocumentChunk
    
    verifier = AnswerVerifier()
    chunk = DocumentChunk(chunk_id="c1", document_id="doc_acme", document_name="acme.pdf", page_number=1, text="ACME Q3 revenue was $150M.", char_count=30)
    
    res = verifier.verify_answer(
        query="What was AI Native Mentor revenue?",
        answer="AI Native Mentor revenue was $150M.",
        retrieved_chunks=[chunk],
        citations=[],
        requested_document_ids=["doc_mentor"]
    )
    assert res["grounded"] is False
    assert "Contaminated" in res["status"]
