import io
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.ingestion import parse_dataset, load_dataset_dataframe
from app.llm import OpenRouterLLMClient, EXACT_REFUSAL_MESSAGE
from app.main import app
from app.models.schemas import ChatRequest, DocumentChunk, RetrievalMode
from app.rag import RAGPipeline
from app.retrieval import BM25SearchEngine, VectorStore


SAMPLE_CSV = Path(__file__).resolve().parent.parent.parent / "data" / "datasets" / "university_faq.csv"


def test_csv_cleaning_removes_missing_and_duplicates(tmp_path):
    csv_file = tmp_path / "dirty.csv"
    csv_file.write_text(
        "id,category,question,answer\n"
        "1,Admissions,What is the deadline?,March 15\n"
        "2,Admissions,What is the deadline?,March 15\n"
        "3,General,,\n"
        "4,Fees,What is tuition?,$6200\n",
        encoding="utf-8",
    )

    df, stats = load_dataset_dataframe(csv_file)
    assert stats["raw_rows"] == 4
    assert stats["dropped_missing"] == 1
    assert stats["dropped_duplicates"] == 1
    assert stats["clean_rows"] == 2
    assert len(df) == 2


def test_json_dataset_parsing_and_row_data(tmp_path):
    json_file = tmp_path / "courses.json"
    payload = {
        "records": [
            {"id": "C1", "category": "AI", "question": "What does CS401 cover?", "answer": "Transformers and RAG."},
            {"id": "C2", "category": "AI", "question": "What does CS401 cover?", "answer": "Transformers and RAG."},
            {"id": "C3", "category": "Systems", "question": "What does CS302 cover?", "answer": "Operating Systems."},
        ]
    }
    json_file.write_text(json.dumps(payload), encoding="utf-8")

    chunks, stats, _ = parse_dataset("doc_json_1", json_file, display_name="courses.json")
    assert stats["raw_rows"] == 3
    assert stats["dropped_duplicates"] == 1
    assert len(chunks) == 2
    assert chunks[0].row_data["question"] == "What does CS401 cover?"
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2


def test_bundled_university_faq_dataset_cleaning():
    assert SAMPLE_CSV.exists()
    chunks, stats, _ = parse_dataset("doc_faq", SAMPLE_CSV, display_name="university_faq.csv")
    assert stats["raw_rows"] == 37
    assert stats["dropped_missing"] == 1
    assert stats["dropped_duplicates"] == 1
    assert stats["clean_rows"] == 35
    assert len(chunks) == 35


def test_vector_store_preserves_row_data_and_similarity(tmp_path):
    old_dir = settings.CHROMA_PERSIST_DIR
    settings.CHROMA_PERSIST_DIR = tmp_path / "chroma_ds"
    try:
        chunks, _, _ = parse_dataset("doc_faq_vec", SAMPLE_CSV, display_name="university_faq.csv")
        vs = VectorStore()
        vs.add_chunks(chunks)

        res = vs.search("What is the annual tuition fee for B.Tech?", top_k=3, document_ids=["doc_faq_vec"])
        assert len(res) > 0
        assert res[0].row_data is not None
        assert res[0].vector_score is not None
        assert "6,200" in res[0].text
    finally:
        settings.CHROMA_PERSIST_DIR = old_dir


def test_dataset_rag_factual_and_out_of_dataset_refusal(tmp_path):
    old_dir = settings.CHROMA_PERSIST_DIR
    settings.CHROMA_PERSIST_DIR = tmp_path / "chroma_rag"
    try:
        chunks, _, _ = parse_dataset("doc_faq_rag", SAMPLE_CSV, display_name="university_faq.csv")
        vs = VectorStore()
        vs.add_chunks(chunks)
        bm25 = BM25SearchEngine()
        bm25.index_chunks(chunks)

        pipeline = RAGPipeline(vs, bm25)

        # Factual question
        res_ok = pipeline.run_advanced_rag(
            ChatRequest(query="What is the minimum attendance requirement for final exams?")
        )
        assert "75%" in res_ok.answer
        assert len(res_ok.citations) >= 1
        assert res_ok.citations[0].similarity_score is not None
        assert res_ok.citations[0].row_data is not None

        # Out-of-dataset refusal
        res_ood = pipeline.run_advanced_rag(
            ChatRequest(query="Who won the FIFA World Cup in 2022?")
        )
        assert res_ood.answer == EXACT_REFUSAL_MESSAGE
        assert res_ood.grounding_status == "Insufficient Evidence"
        assert res_ood.citations == []
    finally:
        settings.CHROMA_PERSIST_DIR = old_dir


def test_groq_and_ollama_provider_routing_with_history(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", "test-groq-key")
    captured = {}

    def fake_post(self, url, headers=None, json=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "The tuition fee is $6,200 [1]."}}]
        }
        return mock_resp

    import httpx
    monkeypatch.setattr(httpx.Client, "post", fake_post)

    client = OpenRouterLLMClient()
    chunk = DocumentChunk(
        chunk_id="c1",
        document_id="d1",
        document_name="university_faq.csv",
        page_number=6,
        text="Question: Tuition?\nAnswer: $6,200 per year.",
        char_count=42,
        vector_score=0.81,
        row_data={"question": "Tuition?", "answer": "$6,200 per year."},
    )
    ans, cits = client.generate_answer(
        query="How much is tuition?",
        context_chunks=[chunk],
        llm_provider="groq",
        llm_model="llama-3.3-70b-versatile",
        chat_history=[{"role": "user", "content": "Tell me about B.Tech fees."}],
    )

    assert "6,200" in ans
    assert "api.groq.com" in captured["url"]
    assert captured["json"]["model"] == "llama-3.3-70b-versatile"
    assert len(captured["json"]["messages"]) == 3  # system + 1 history + current user
    assert "I could not find this information in the provided dataset." in captured["json"]["messages"][0]["content"]
    assert cits[0].similarity_score == 0.81


def test_api_llm_models_and_csv_upload():
    client = TestClient(app)
    resp = client.get("/api/llm/models")
    assert resp.status_code == 200
    data = resp.json()
    assert any(m["provider"] == "groq" for m in data["models"])
    assert any(m["provider"] == "ollama" for m in data["models"])

    csv_bytes = b"id,question,answer\n1,What is library hours?,8 AM to 11 PM\n"
    up = client.post(
        "/api/documents/upload",
        files={"file": ("test_faq.csv", io.BytesIO(csv_bytes), "application/csv")},
    )
    assert up.status_code == 200
    assert up.json()["file_type"] == "csv"


def test_resume_pdf_projects_query_strips_filename_and_grounds(tmp_path):
    import fitz
    from app.ingestion import parse_pdf, DocumentChunker
    from app.models.schemas import ChunkingStrategy
    from app.rag import QueryTransformer

    pdf_path = tmp_path / "K RAVI SHANKAR PATRO.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (40, 40),
        "K. RAVI SHANKAR PATRO\n+91 7848977234 | test@gmail.com\n"
        "PROJECTS\n"
        "IntelliDoc - Agentic AI Document Research Platform\n"
        "Built with Python, FastAPI, ChromaDB, and LangGraph.\n"
        "MiniLLaMA - LLaMA-Style Transformer from Scratch\n"
        "Implemented a 2.76M parameter Transformer with GQA and RoPE.\n",
        fontsize=10,
    )
    doc.save(str(pdf_path))
    doc.close()

    old_dir = settings.CHROMA_PERSIST_DIR
    settings.CHROMA_PERSIST_DIR = tmp_path / "chroma_resume"
    try:
        parsed = parse_pdf(pdf_path)
        chunks = DocumentChunker(600, 100).chunk_document("doc_resume", parsed, ChunkingStrategy.FIXED_SIZE)
        vs = VectorStore()
        vs.add_chunks(chunks)
        bm = BM25SearchEngine()
        bm.index_chunks(chunks)
        pipe = RAGPipeline(vs, bm)

        cleaned_q, matched = QueryTransformer.strip_document_references(
            "projects mentioned in the k ravi shankar patro pdf",
            ["K RAVI SHANKAR PATRO.pdf"],
        )
        assert matched is True
        assert "ravi" not in cleaned_q.lower()

        res = pipe.run_advanced_rag(ChatRequest(query=cleaned_q, user_scoped=matched))
        assert "IntelliDoc" in res.answer
        assert "MiniLLaMA" in res.answer
        # Offline test run (no LLM): the extractive fallback is labelled as unverified.
        from app.llm.openrouter_client import FALLBACK_PROVIDER, FALLBACK_STATUS
        expected = FALLBACK_STATUS if res.technical_details.llm_provider == FALLBACK_PROVIDER else "Fully Supported"
        assert res.grounding_status == expected
    finally:
        settings.CHROMA_PERSIST_DIR = old_dir


def test_all_three_rag_modes_find_jd_stipend_consistently(tmp_path):
    import fitz
    from app.agents import AgenticRAGGraph
    from app.ingestion import parse_pdf, DocumentChunker
    from app.models.schemas import ChunkingStrategy
    from app.rag import QueryTransformer

    pdf_path = tmp_path / "JD_Internz Valley.pdf"
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text(
        (40, 40),
        "Job Description - Business Development Associate (BDA)\n"
        "Company: Internzvalley\nIndustry: E-Learning\nLocation: Bangalore\n"
        "Role Overview\nPromoting Internzvalley training programs.\n",
        fontsize=10,
    )
    p2 = doc.new_page()
    p2.insert_text(
        (40, 40),
        "Bangalore https://internzvalley.in/\n"
        "Who Should Apply?\n"
        "\uf0b7 Passionate about education and career growth\n"
        "\uf0b7 Confident communicators with persuasive skills\n"
        "\uf0b7 Target-driven and performance-oriented\n"
        "\uf0b7 Comfortable working in a fast-paced sales environment\n"
        "Stipend & Benefits:\n"
        "\uf0b7 Probation Period (3 months): 15,000 (Fixed) + Incentives up to 15,000\n"
        "\uf0b7 Post-Probation (Full-time CTC): 8.5 LPA (6 LPA + 2.5 LPA Incentives)\n",
        fontsize=10,
    )
    doc.save(str(pdf_path))
    doc.close()

    old_dir = settings.CHROMA_PERSIST_DIR
    settings.CHROMA_PERSIST_DIR = tmp_path / "chroma_jd"
    try:
        parsed = parse_pdf(pdf_path)
        assert "\uf0b7" not in parsed.pages[1].text
        chunks = DocumentChunker(600, 100).chunk_document("doc_jd", parsed, ChunkingStrategy.FIXED_SIZE)
        vs = VectorStore()
        vs.add_chunks(chunks)
        bm = BM25SearchEngine()
        bm.index_chunks(chunks)

        pipe = RAGPipeline(vs, bm)
        agent = AgenticRAGGraph(vs, bm)

        cleaned_q, matched = QueryTransformer.strip_document_references(
            "stipend mentioned in jd internz valley pdf",
            ["JD_Internz Valley.pdf"],
        )
        assert matched is True

        req_basic = ChatRequest(query=cleaned_q, retrieval_mode=RetrievalMode.BASIC_RAG, user_scoped=matched)
        req_adv = ChatRequest(query=cleaned_q, retrieval_mode=RetrievalMode.ADVANCED_RAG, user_scoped=matched)
        req_agent = ChatRequest(query=cleaned_q, retrieval_mode=RetrievalMode.AGENTIC_RAG, user_scoped=matched)

        res_basic = pipe.run_basic_rag(req_basic)
        res_adv = pipe.run_advanced_rag(req_adv)
        res_agent = agent.run(req_agent)

        for r in (res_basic, res_adv, res_agent):
            assert "15,000" in r.answer
            assert "8.5 LPA" in r.answer
            assert "insufficient" not in r.grounding_status.lower()
    finally:
        settings.CHROMA_PERSIST_DIR = old_dir
