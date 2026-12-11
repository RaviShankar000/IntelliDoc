"""Regression tests for the session-isolation, concurrency, citation and mode fixes."""
import io
import json
import threading
import time

import fitz
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.config import settings
from app.models.schemas import ChatRequest, DocumentChunk, RetrievalMode
from app.api import routes_documents as rd
from app.api.routes_chat import handle_chat_request
from app.llm import OpenRouterLLMClient
from app.retrieval import BM25SearchEngine, VectorStore

client = TestClient(app)
SESSION_A = {"X-Session-Id": "session-aaaaaaaa"}
SESSION_B = {"X-Session-Id": "session-bbbbbbbb"}


def _pdf_bytes(text: str, pages=None) -> bytes:
    doc = fitz.open()
    for page_text in (pages or [text]):
        page = doc.new_page(width=612, height=792)
        page.insert_textbox(fitz.Rect(50, 50, 562, 700), page_text, fontsize=11)
    data = doc.write()
    doc.close()
    return data


def _upload(name: str, data: bytes, headers: dict) -> str:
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


# --- Session isolation -------------------------------------------------------

def test_sessions_cannot_see_or_query_each_others_documents():
    doc_a = _upload("secret_a.pdf", _pdf_bytes("Zorblax launch code is 7781 for project Quillfeather."), SESSION_A)
    try:
        ids_b = {d["id"] for d in client.get("/api/documents", headers=SESSION_B).json()}
        assert doc_a not in ids_b
        assert doc_a in {d["id"] for d in client.get("/api/documents", headers=SESSION_A).json()}

        # session_id is never leaked in API responses
        assert all("session_id" not in d for d in client.get("/api/documents", headers=SESSION_A).json())

        assert client.get(f"/api/documents/{doc_a}/chunks", headers=SESSION_B).status_code == 404
        assert client.get(f"/api/documents/status/{doc_a}", headers=SESSION_B).status_code == 404
        assert client.delete(f"/api/documents/{doc_a}", headers=SESSION_B).status_code == 404

        # Explicitly selecting another session's document is refused
        r = client.post("/api/chat", json={"query": "What is the Zorblax launch code?", "document_ids": [doc_a]}, headers=SESSION_B)
        assert r.status_code in (400, 404)

        # Unscoped chat from session B never retrieves session A's chunks
        r = client.post("/api/chat", json={"query": "What is the Zorblax launch code?"}, headers=SESSION_B)
        if r.status_code == 200:
            assert all(c["document_id"] != doc_a for c in r.json()["retrieved_chunks"])
            assert "7781" not in r.json()["answer"]

        # Owner can query it
        r = client.post("/api/chat", json={"query": "What is the Zorblax launch code?"}, headers=SESSION_A)
        assert r.status_code == 200
        assert any(c["document_id"] == doc_a for c in r.json()["retrieved_chunks"])
    finally:
        assert client.delete(f"/api/documents/{doc_a}", headers=SESSION_A).status_code == 200
    assert not (settings.UPLOAD_DIR / f".{doc_a}.meta").exists()


def test_invalid_session_header_falls_back_to_public():
    assert rd.normalize_session_id("../../etc") == rd.PUBLIC_SESSION
    assert rd.normalize_session_id(None) == rd.PUBLIC_SESSION
    assert rd.normalize_session_id("abcDEF12-_x") == "abcDEF12-_x"


def test_upload_filename_is_sanitized():
    assert rd.sanitize_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert rd.sanitize_filename("..\\..\\evil name$.pdf") == "evil name.pdf"
    assert rd.sanitize_filename("....pdf").endswith(".pdf")


# --- Structure-aware mode -----------------------------------------------------

def test_structure_aware_with_only_csv_falls_back_instead_of_crashing():
    csv = b"id,question,answer\n1,What are library hours?,8 AM to 11 PM on weekdays\n"
    r = client.post("/api/documents/upload", files={"file": ("hours.csv", io.BytesIO(csv), "text/csv")}, headers=SESSION_A)
    doc_id = r.json()["id"]
    for _ in range(300):
        if client.get(f"/api/documents/status/{doc_id}", headers=SESSION_A).json()["indexed"]:
            break
        time.sleep(0.2)
    try:
        r = client.post(
            "/api/chat",
            json={"query": "What are the library hours?", "retrieval_mode": "structure_aware", "document_ids": [doc_id]},
            headers=SESSION_A,
        )
        assert r.status_code == 200, r.text
        titles = [s["title"] for s in r.json()["technical_details"]["trace_steps"]]
        assert titles[0] == "Structure-Aware Mode Unavailable"
    finally:
        client.delete(f"/api/documents/{doc_id}", headers=SESSION_A)


def test_structure_aware_navigates_to_matching_section_and_verifies():
    pages = [
        "SECTION 1: OVERVIEW\nNimbus Labs builds weather drones.",
        "SECTION 2: PRICING\nThe Nimbus Pro drone costs 1,450 dollars per unit.",
    ]
    doc_id = _upload("nimbus.pdf", _pdf_bytes("", pages=pages), SESSION_A)
    try:
        r = client.post(
            "/api/chat",
            json={"query": "What does the Nimbus Pro drone cost? (pricing)", "retrieval_mode": "structure_aware", "document_ids": [doc_id]},
            headers=SESSION_A,
        ).json()
        assert "1,450" in r["answer"]
        assert r["grounding_status"] != "Insufficient Evidence"
        assert all(c["page_number"] == 2 for c in r["citations"])
    finally:
        client.delete(f"/api/documents/{doc_id}", headers=SESSION_A)


# --- RLM mode ---------------------------------------------------------------

def test_rlm_uses_query_keywords_and_refuses_unrelated_questions():
    doc_id = _upload("orchard.pdf", _pdf_bytes("The orchard harvested 320 crates of Honeycrisp apples in October."), SESSION_A)
    try:
        ok = client.post("/api/chat", json={"query": "How many Honeycrisp crates were harvested?", "retrieval_mode": "rlm_mode"}, headers=SESSION_A).json()
        assert "320" in ok["answer"]
        assert any("search_context('honeycrisp')" in s["title"] for s in ok["technical_details"]["trace_steps"])

        bad = client.post("/api/chat", json={"query": "Who won the FIFA World Cup in 2022?", "retrieval_mode": "rlm_mode"}, headers=SESSION_A).json()
        assert bad["grounding_status"] == "Insufficient Evidence"
        assert bad["citations"] == []
    finally:
        client.delete(f"/api/documents/{doc_id}", headers=SESSION_A)


# --- Vector store hygiene / rehydration ------------------------------------

def test_prune_removes_vectors_of_unknown_documents(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "CHROMA_PERSIST_DIR", tmp_path / "chroma_prune")
    vs = VectorStore()
    mk = lambda cid, did: DocumentChunk(chunk_id=cid, document_id=did, document_name="x.pdf", page_number=1, text=f"text {cid}", char_count=6)
    vs.add_chunks([mk("k1", "doc_keep"), mk("o1", "doc_orphan"), mk("o2", "doc_orphan")])
    assert vs.prune_documents_except({"doc_keep"}) == ["doc_orphan"]
    assert vs.get_document_chunks("doc_orphan") == []
    assert vs.get_document_chunks("doc_keep") == ["k1"]


def test_rehydrate_restores_owner_and_ttl_reuses_vectors_and_hides_unowned(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path)
    saved_docs, saved_chunks = dict(rd.DOCUMENT_REGISTRY), dict(rd.CHUNK_REGISTRY)
    rd.DOCUMENT_REGISTRY.clear()
    rd.CHUNK_REGISTRY.clear()
    try:
        owned = tmp_path / "doc_1234abcd_owned.pdf"
        owned.write_bytes(_pdf_bytes("Owned document about turbines."))
        (tmp_path / ".doc_1234abcd.meta").write_text(json.dumps({
            "session_id": "session-aaaaaaaa", "original_name": "owned.pdf",
            "uploaded_at": "2026-01-01T00:00:00+00:00", "last_used_at": None, "sample_document": False,
        }))
        legacy = tmp_path / "doc_9999eeee_legacy.pdf"
        legacy.write_bytes(_pdf_bytes("Legacy document without owner."))

        calls = []
        real_add = rd.vector_store.add_chunks
        monkeypatch.setattr(rd.vector_store, "add_chunks", lambda chunks: (calls.append(chunks[0].document_id), real_add(chunks)))
        rd.rehydrate_documents_from_disk()
        first_calls = list(calls)

        meta = rd.DOCUMENT_REGISTRY["doc_1234abcd"]
        assert meta.session_id == "session-aaaaaaaa"
        assert meta.uploaded_at == "2026-01-01T00:00:00+00:00"  # TTL clock not reset by restart
        assert rd.DOCUMENT_REGISTRY["doc_9999eeee"].session_id == rd.UNOWNED_SESSION
        assert "doc_9999eeee" not in rd.visible_documents("session-aaaaaaaa")
        assert "doc_9999eeee" not in rd.visible_documents(None)

        # Second boot: vectors already present -> nothing re-embedded
        rd.DOCUMENT_REGISTRY.clear()
        rd.CHUNK_REGISTRY.clear()
        calls.clear()
        rd.rehydrate_documents_from_disk()
        assert set(first_calls) == {"doc_1234abcd", "doc_9999eeee"}
        assert calls == []
    finally:
        for d in ("doc_1234abcd", "doc_9999eeee"):
            rd.vector_store.delete_document(d)
        rd.DOCUMENT_REGISTRY.clear()
        rd.CHUNK_REGISTRY.clear()
        rd.DOCUMENT_REGISTRY.update(saved_docs)
        rd.CHUNK_REGISTRY.update(saved_chunks)
        rd._rebuild_bm25_index()


# --- LLM client -------------------------------------------------------------

def test_citation_ids_match_prompt_source_numbers_after_dedup(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", "k")
    captured = {}

    def fake_post(self, url, headers=None, json=None):
        captured["prompt"] = json["messages"][-1]["content"]
        from unittest.mock import MagicMock
        m = MagicMock(status_code=200)
        m.json.return_value = {"choices": [{"message": {"content": "Answer [2]."}}]}
        return m

    import httpx
    monkeypatch.setattr(httpx.Client, "post", fake_post)
    mk = lambda cid, page, text: DocumentChunk(chunk_id=cid, document_id="d", document_name="r.pdf", page_number=page, text=text, char_count=len(text))
    chunks = [mk("a", 1, "Alpha fact."), mk("a2", 1, "Alpha fact."), mk("b", 2, "Beta fact.")]
    _, cits = OpenRouterLLMClient().generate_answer("q", chunks, llm_provider="groq")
    assert [c.citation_id for c in cits] == [1, 2]
    assert cits[1].page_number == 2
    assert "[2] r.pdf — Page 2" in captured["prompt"]
    assert "[3]" not in captured["prompt"]


def test_last_used_provider_is_per_thread():
    llm = OpenRouterLLMClient()
    results = {}

    def worker(name, delay):
        llm.last_used_provider = name
        time.sleep(delay)
        results[name] = llm.last_used_provider

    threads = [threading.Thread(target=worker, args=("groq", 0.05)), threading.Thread(target=worker, args=("ollama", 0.0))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results == {"groq": "groq", "ollama": "ollama"}


# --- BM25 concurrency -------------------------------------------------------

def test_bm25_search_is_consistent_while_reindexing():
    engine = BM25SearchEngine()
    mk = lambda i: DocumentChunk(chunk_id=f"c{i}", document_id="d", document_name="x", page_number=1, text=f"token{i} shared words", char_count=10)
    small = [mk(i) for i in range(3)]
    large = [mk(i) for i in range(400)]
    engine.index_chunks(small)
    errors = []
    stop = threading.Event()

    def searcher():
        while not stop.is_set():
            try:
                engine.search("shared token2", top_k=5)
            except Exception as e:  # IndexError before the fix
                errors.append(e)

    t = threading.Thread(target=searcher)
    t.start()
    for _ in range(30):
        engine.index_chunks(large)
        engine.index_chunks(small)
    stop.set()
    t.join()
    assert errors == []


# --- Agentic retry -------------------------------------------------------

def test_agentic_replan_adds_new_variants_and_stops_when_exhausted():
    from app.api.routes_chat import agentic_graph
    state = {"user_query": "turbine maintenance interval", "sub_queries": ["turbine maintenance interval"], "trace_steps": []}
    added = []
    while agentic_graph._node_replan(state):
        added.append(state["sub_queries"][-1])
    # the keyword-only form equals the original here, so the first new variant is a single term
    assert added == ["turbine", "maintenance", "interval"]


# --- LLM rate-limit retry ---------------------------------------------------

def test_llm_retries_rate_limit_then_succeeds(monkeypatch):
    from unittest.mock import MagicMock
    import httpx
    import app.llm.openrouter_client as oc

    monkeypatch.setattr(settings, "GROQ_API_KEY", "k")
    monkeypatch.setattr(oc.time, "sleep", lambda s: None)
    calls = []

    def fake_post(self, url, headers=None, json=None):
        calls.append(1)
        if len(calls) < 3:
            return MagicMock(status_code=429, headers={}, text="Rate limit reached. Please try again in 1.2s.")
        m = MagicMock(status_code=200)
        m.json.return_value = {"choices": [{"message": {"content": "Answer from Groq [1]."}}]}
        return m

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    chunk = DocumentChunk(chunk_id="c", document_id="d", document_name="x.csv", page_number=1, text="fact", char_count=4)
    llm = OpenRouterLLMClient()
    ans, _ = llm.generate_answer("q", [chunk], llm_provider="groq")
    assert ans == "Answer from Groq [1]."
    assert len(calls) == 3
    assert llm.last_used_provider == "groq"


def test_scoped_gate_keeps_low_ce_chunk_that_contains_query_keyword():
    """Regression: a mixed-topic JD page ("Who Should Apply ... Stipend & Benefits")
    got CE ≈ -9.3 and was rejected even though the user selected the doc and the
    chunk literally contains "stipend"."""
    from app.models.schemas import DocumentChunk
    from app.rag.relevance_gate import _chunk_is_relevant

    def chunk(text):
        return DocumentChunk(
            chunk_id="c1", document_id="doc_x", document_name="JD.pdf", text=text,
            page_number=2, char_count=len(text),
            vector_score=0.27, rerank_score=-9.33,
        )

    stipend = chunk("Who Should Apply? Passionate communicators. Stipend & Benefits: Probation 15,000 (Fixed)")
    ok, reason = _chunk_is_relevant(stipend, None, True, user_scoped=True, query="tell the stipend mentioned")
    assert ok and "keyword_match" in reason

    unrelated = chunk("Who Should Apply? Passionate communicators with persuasive skills")
    ok, _ = _chunk_is_relevant(unrelated, None, True, user_scoped=True, query="tell the stipend mentioned")
    assert not ok


def test_llm_badge_reports_skipped_when_no_llm_call_is_made():
    from app.llm.openrouter_client import OpenRouterLLMClient, SKIPPED_LLM_MODEL

    client = OpenRouterLLMClient()
    client.reset_usage()
    assert client.last_used_provider is None
    assert client.last_used_model == SKIPPED_LLM_MODEL


# --- Upload robustness ------------------------------------------------------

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


def test_index_errors_are_friendly_and_visible_only_to_uploader():
    from fastapi import HTTPException
    from app.api import routes_documents as rd

    msg = rd.record_index_error("doc_0badf00d", "owner-session-1", AttributeError("'int' object has no attribute 'lower'"))
    assert msg == rd.GENERIC_INDEX_ERROR
    with pytest.raises(HTTPException) as owner:
        rd.get_index_status("doc_0badf00d", "owner-session-1")
    assert owner.value.status_code == 422
    with pytest.raises(HTTPException) as other:
        rd.get_index_status("doc_0badf00d", "someone-else-1")
    assert other.value.status_code == 404
    rd.INDEX_ERRORS.pop("doc_0badf00d", None)


# --- Chat input -------------------------------------------------------------

def test_chat_request_rejects_blank_and_oversized_queries():
    from pydantic import ValidationError
    from app.models.schemas import ChatRequest, MAX_QUERY_CHARS

    assert ChatRequest(query="  library hours  ").query == "library hours"
    for bad in ["", "   ", "x" * (MAX_QUERY_CHARS + 1)]:
        with pytest.raises(ValidationError):
            ChatRequest(query=bad)
    with pytest.raises(ValidationError):
        ChatRequest(query="ok", top_k=500)


def test_small_talk_gets_a_conversational_reply_without_retrieval():
    from app.api.routes_chat import handle_chat_request
    from app.models.schemas import ChatRequest
    from app.rag.small_talk import small_talk_reply

    assert small_talk_reply("Hi!") and small_talk_reply("thank you") and small_talk_reply("  BYE ")
    assert small_talk_reply("hi, what are the library hours?") is None

    # Works even when the session has no documents at all (no 400 from scoping).
    response = handle_chat_request(ChatRequest(query="hello"), "empty-session-123")
    assert response.grounding_status == "Conversational"
    assert "could not find" not in response.answer.lower()


def test_history_is_only_added_to_genuine_follow_ups():
    from app.rag.query_transformer import QueryTransformer

    qt = QueryTransformer()
    history = ["What are the library hours?"]
    # Self-contained question: the previous topic must not leak in.
    assert qt.transform_query("When is the add/drop deadline?", history) == "When is the add/drop deadline?"
    # Real follow-ups get context from the previous turn.
    assert "library" in qt.transform_query("What about Sunday?", history)
    assert "library" in qt.transform_query("Is it open on holidays?", history)
    assert "library" in qt.transform_query("timings?", history)


SAMPLE_CSV = __import__("pathlib").Path(__file__).resolve().parents[2] / "data" / "datasets" / "university_faq.csv"


def _chunk(doc_id: str, text: str) -> DocumentChunk:
    return DocumentChunk(chunk_id=f"{doc_id}_c1", document_id=doc_id, document_name="faq.csv",
                         page_number=1, text=text, char_count=len(text))


def test_spelling_correction_fixes_typos_but_not_out_of_dataset_words():
    from app.ingestion import parse_dataset
    from app.retrieval import BM25SearchEngine

    chunks, _, _ = parse_dataset("d", SAMPLE_CSV, display_name="university_faq.csv")
    bm = BM25SearchEngine()
    bm.index_chunks(chunks)
    assert bm.correct_spelling("wat is the attendnce requirment") == "wat is the attendance requirement"
    for q in ["how much is the parking fee", "Who won the FIFA World Cup?", "Who is the CEO of Google?"]:
        assert bm.correct_spelling(q) == q


def test_partial_answer_with_citations_is_not_treated_as_a_refusal():
    from app.models.schemas import Citation
    from app.rag.answer_verifier import AnswerVerifier
    from app.rag.relevance_gate import is_refusal_only

    chunk = _chunk("doc_a", "Annual tuition for B.Tech programs is $6,200 per academic year.")
    cit = Citation(citation_id=1, document_id="doc_a", document_name="faq.csv", page_number=1,
                   snippet=chunk.text, similarity_score=0.7)
    partial = "Tuition is $6,200 per year [1]. The parking fee is not available in the provided dataset."
    result = AnswerVerifier().verify_answer("fee and parking", partial, [chunk], [cit])
    assert result["grounded"] and result["status"] != "Insufficient Evidence"

    refusal = "I could not find this information in the provided dataset."
    assert is_refusal_only(refusal) and not is_refusal_only(partial)
    assert AnswerVerifier().verify_answer("q", refusal, [chunk], [])["status"] == "Insufficient Evidence"


class _FakeResp:
    def __init__(self, status, text="", content=None):
        self.status_code, self.text, self.headers = status, text, {}
        self._content = content

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


def _fake_groq(monkeypatch, responses_by_model, calls, sleeps):
    import httpx
    from app.llm import openrouter_client as oc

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
    return oc.OpenRouterLLMClient()


def test_groq_switches_to_backup_model_immediately_on_daily_limit(monkeypatch):
    calls, sleeps = [], []
    daily = _FakeResp(429, "Rate limit reached ... on tokens per day (TPD): Limit 200000. Please try again in 7m28s")
    client = _fake_groq(monkeypatch, {
        "openai/gpt-oss-120b": [daily],
        "openai/gpt-oss-20b": [_FakeResp(200, content="Tuition is $6,200 [1].")],
    }, calls, sleeps)
    chunk = _chunk("doc_a", "Annual tuition for B.Tech programs is $6,200.")
    answer, _ = client.generate_answer("tuition?", [chunk], llm_provider="groq")
    assert answer == "Tuition is $6,200 [1]."
    assert calls == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]  # no retries on a daily limit
    assert sleeps == []
    assert client.last_used_provider == "groq" and client.last_used_model == "openai/gpt-oss-20b"


def test_groq_retries_once_on_per_minute_limit_then_uses_backup(monkeypatch):
    calls, sleeps = [], []
    minute = _FakeResp(429, "Rate limit reached on tokens per minute (TPM). Please try again in 1.5s")
    client = _fake_groq(monkeypatch, {
        "openai/gpt-oss-120b": [minute],
        "openai/gpt-oss-20b": [_FakeResp(200, content="ok [1]")],
    }, calls, sleeps)
    answer, _ = client.generate_answer("q", [_chunk("doc_a", "text")], llm_provider="groq")
    assert answer == "ok [1]"
    assert calls == ["openai/gpt-oss-120b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    assert len(sleeps) == 1 and sleeps[0] < 5


def test_groq_main_model_used_when_available(monkeypatch):
    calls, sleeps = [], []
    client = _fake_groq(monkeypatch, {"openai/gpt-oss-120b": [_FakeResp(200, content="fine [1]")],
                                      "openai/gpt-oss-20b": [_FakeResp(200, content="backup")]}, calls, sleeps)
    answer, _ = client.generate_answer("q", [_chunk("doc_a", "text")], llm_provider="groq")
    assert answer == "fine [1]" and calls == ["openai/gpt-oss-120b"]
    assert client.last_used_model == "openai/gpt-oss-120b"
