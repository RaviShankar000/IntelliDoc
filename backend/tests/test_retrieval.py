from app.models.schemas import DocumentChunk
from app.retrieval import reciprocal_rank_fusion, ContextCompressor
import threading
from app.retrieval import BM25SearchEngine


def test_hybrid_rrf_fusion():
    c1 = DocumentChunk(chunk_id="c1", document_id="d1", document_name="doc.pdf", page_number=1, text="Q3 revenue was 50M", char_count=18)
    c2 = DocumentChunk(chunk_id="c2", document_id="d1", document_name="doc.pdf", page_number=2, text="Error 404 authentication failure", char_count=30)
    
    vec_results = [c1, c2]
    bm25_results = [c2, c1]
    
    fused = reciprocal_rank_fusion(vec_results, bm25_results, k=60, top_k=5)
    assert len(fused) == 2
    assert fused[0].rrf_score > 0
    assert fused[0].rrf_score == fused[1].rrf_score  # Symmetry in top swap

def test_context_compressor():
    c1 = DocumentChunk(chunk_id="c1", document_id="d1", document_name="doc.pdf", page_number=1, text="Acme Corp achieved high growth. Q3 revenue was $50 million. The weather in July was sunny.", char_count=90)
    compressor = ContextCompressor()
    compressed = compressor.compress_chunks("What was Q3 revenue?", [c1])
    
    assert len(compressed) == 1
    assert "Q3 revenue" in compressed[0].compressed_text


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
