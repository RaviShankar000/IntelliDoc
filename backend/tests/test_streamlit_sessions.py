"""Each Streamlit browser session must get its own vector index."""
from pathlib import Path



ROOT = Path(__file__).resolve().parents[2]
SAMPLE_CSV = ROOT / "data" / "datasets" / "university_faq.csv"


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
