"""Document isolation between browser sessions, uploads and restarts (FastAPI)."""
import json
import pytest
from app.config import settings
from app.models.schemas import DocumentChunk
from app.api import routes_documents as rd
from app.retrieval import VectorStore
from helpers import client, SESSION_A, SESSION_B, pdf_bytes, upload_and_wait


def test_sessions_cannot_see_or_query_each_others_documents():
    doc_a = upload_and_wait("secret_a.pdf", pdf_bytes("Zorblax launch code is 7781 for project Quillfeather."), SESSION_A)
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
        owned.write_bytes(pdf_bytes("Owned document about turbines."))
        (tmp_path / ".doc_1234abcd.meta").write_text(json.dumps({
            "session_id": "session-aaaaaaaa", "original_name": "owned.pdf",
            "uploaded_at": "2026-01-01T00:00:00+00:00", "last_used_at": None, "sample_document": False,
        }))
        legacy = tmp_path / "doc_9999eeee_legacy.pdf"
        legacy.write_bytes(pdf_bytes("Legacy document without owner."))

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
