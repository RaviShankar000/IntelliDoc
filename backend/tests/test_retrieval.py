import pytest
from app.models.schemas import DocumentChunk
from app.retrieval import VectorStore, BM25SearchEngine, reciprocal_rank_fusion, ContextCompressor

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
