import re
from typing import List, Dict, Optional, Set
from app.models.schemas import DocumentChunk

def _normalize_text(text: str) -> str:
    """Normalize text for duplicate content detection."""
    return re.sub(r'\s+', ' ', (text or '').strip().lower())

class DocumentScopeError(RuntimeError):
    """A retrieval result came from a document the request is not allowed to see."""


def reciprocal_rank_fusion(
    vector_results: List[DocumentChunk],
    bm25_results: List[DocumentChunk],
    k: int = 60,
    top_k: int = 25,
    requested_document_ids: Optional[List[str]] = None
) -> List[DocumentChunk]:
    """
    Combines dense Vector search results and sparse BM25 keyword search results
    using Reciprocal Rank Fusion (RRF), while strictly removing duplicate chunks.
    
    RRF_Score(doc) = 1/(k + rank_vector) + 1/(k + rank_bm25)
    """
    if requested_document_ids:
        # Document isolation check. Explicit (not `assert`) so it can't be disabled with python -O.
        for source, results in (("vector", vector_results), ("BM25", bm25_results)):
            for c in results:
                if c.document_id not in requested_document_ids:
                    raise DocumentScopeError(
                        f"{source} candidate {c.chunk_id} belongs to unrequested document {c.document_id}"
                    )

    rrf_map: Dict[str, float] = {}
    chunk_map: Dict[str, DocumentChunk] = {}

    # Process Vector Results
    for rank_idx, chunk in enumerate(vector_results, start=1):
        cid = chunk.chunk_id
        chunk_map[cid] = chunk
        rrf_map[cid] = rrf_map.get(cid, 0.0) + (1.0 / (k + rank_idx))

    # Process BM25 Results
    for rank_idx, chunk in enumerate(bm25_results, start=1):
        cid = chunk.chunk_id
        if cid in chunk_map:
            # Merge BM25 rank/score into existing vector chunk record
            existing = chunk_map[cid]
            existing.bm25_rank = chunk.bm25_rank
            existing.bm25_score = chunk.bm25_score
        else:
            chunk_map[cid] = chunk

        rrf_map[cid] = rrf_map.get(cid, 0.0) + (1.0 / (k + rank_idx))

    # Sort chunks by fused RRF score descending
    sorted_cids = sorted(rrf_map.keys(), key=lambda x: rrf_map[x], reverse=True)

    fused_chunks: List[DocumentChunk] = []
    seen_hashes: Set[str] = set()
    seen_keys: Set[tuple] = set()

    for cid in sorted_cids:
        ch = chunk_map[cid]
        ch.rrf_score = round(rrf_map[cid], 6)
        
        # Deduplication check: stable key + normalized content hash
        stable_key = (ch.document_id, ch.page_number, ch.chunk_id)
        norm_txt = _normalize_text(ch.text)
        txt_hash = f"{ch.document_name}_p{ch.page_number}_{hash(norm_txt)}"

        if stable_key in seen_keys or txt_hash in seen_hashes:
            continue

        seen_keys.add(stable_key)
        seen_hashes.add(txt_hash)
        fused_chunks.append(ch)

        if len(fused_chunks) >= top_k:
            break

    if requested_document_ids:
        if not all(ch.document_id in requested_document_ids for ch in fused_chunks):
            raise DocumentScopeError("Fused pool contains unrequested documents")

    return fused_chunks
