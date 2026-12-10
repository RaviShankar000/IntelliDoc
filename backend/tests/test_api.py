import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def wait_until_indexed(doc_id, headers=None, timeout=60):
    """Uploads are indexed in a background thread; poll like the frontend does."""
    import time
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/documents/status/{doc_id}", headers=headers or {})
        assert r.status_code == 200, r.text
        if r.json()["indexed"]:
            return
        time.sleep(0.2)
    raise AssertionError(f"{doc_id} was not indexed within {timeout}s")

def test_health_check_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"

def test_list_documents_endpoint():
    response = client.get("/api/documents")
    assert response.status_code == 200
    docs = response.json()
    assert isinstance(docs, list)

def test_chat_advanced_rag():
    # First upload a minimal sample PDF to populate the test registry
    import fitz
    import io
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_textbox(fitz.Rect(50, 50, 562, 200), "ACME Corporation Q3 2025 revenue was 126.4 million dollars.", fontsize=12)
    pdf_bytes = doc.write()
    doc.close()

    up = client.post(
        "/api/documents/upload",
        files={"file": ("Sample_Report.pdf", io.BytesIO(pdf_bytes), "application/pdf")}
    )
    assert up.status_code == 200
    wait_until_indexed(up.json()["id"])

    payload = {
        "query": "What was the company revenue in Q3 2025?",
        "retrieval_mode": "advanced_rag"
    }
    response = client.post("/api/chat", json=payload)
    assert response.status_code == 200
    res = response.json()
    assert "answer" in res
    assert "grounding_status" in res
    assert res["technical_details"]["execution_time_ms"] > 0

def test_retrieval_strategy_comparison():
    payload = {
        "query": "Compare Q1 and Q3 revenue and main reasons for change",
        "retrieval_mode": "advanced_rag"
    }
    response = client.post("/api/retrieval/compare", json=payload)
    assert response.status_code == 200
    res = response.json()
    assert len(res["results"]) == 3
    assert res["results"][0]["mode"] == "basic_rag"
    assert res["results"][1]["mode"] == "advanced_rag"
    assert res["results"][2]["mode"] == "agentic_rag"
