"""Shared helpers for the test suite (API client, sample files, fake LLM server)."""
import io
import time
import fitz
from fastapi.testclient import TestClient
from app.main import app
from app.models.schemas import DocumentChunk
from pathlib import Path

client = TestClient(app)


SESSION_A = {"X-Session-Id": "session-aaaaaaaa"}


SESSION_B = {"X-Session-Id": "session-bbbbbbbb"}


def pdf_bytes(text: str, pages=None) -> bytes:
    doc = fitz.open()
    for page_text in (pages or [text]):
        page = doc.new_page(width=612, height=792)
        page.insert_textbox(fitz.Rect(50, 50, 562, 700), page_text, fontsize=11)
    data = doc.write()
    doc.close()
    return data


def upload_and_wait(name: str, data: bytes, headers: dict) -> str:
    r = client.post("/api/documents/upload", files={"file": (name, io.BytesIO(data), "application/pdf")}, headers=headers)
    assert r.status_code == 200, r.text
    doc_id = r.json()["id"]
    deadline = time.time() + 60
    while time.time() < deadline:
        s = client.get(f"/api/documents/status/{doc_id}", headers=headers)
        assert s.status_code == 200, s.text
        if s.json()["indexed"]:
            return doc_id
        time.sleep(0.2)
    raise AssertionError("indexing timed out")


SAMPLE_CSV = Path(__file__).resolve().parents[2] / "data" / "datasets" / "university_faq.csv"


def make_chunk(doc_id: str, text: str) -> DocumentChunk:
    return DocumentChunk(chunk_id=f"{doc_id}_c1", document_id=doc_id, document_name="faq.csv",
                         page_number=1, text=text, char_count=len(text))


class FakeResponse:
    def __init__(self, status, text="", content=None):
        self.status_code, self.text, self.headers = status, text, {}
        self._content = content

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


def fake_groq_client(monkeypatch, responses_by_model, calls, sleeps):
    import httpx
    from app.llm import llm_client as oc

    class FakeClient:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def post(self, url, headers=None, json=None):
            calls.append(json["model"])
            queue = responses_by_model[json["model"]]
            return queue.pop(0) if len(queue) > 1 else queue[0]

    monkeypatch.setattr(httpx, "Client", FakeClient)
    monkeypatch.setattr(oc.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(oc.settings, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(oc.settings, "GROQ_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(oc.settings, "GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")
    return oc.LLMClient()
