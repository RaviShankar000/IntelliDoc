import re
from typing import List, Optional
from app.models.schemas import DocumentChunk

class BM25SearchEngine:
    def __init__(self):
        self.chunks: List[DocumentChunk] = []
        self.tokenized_corpus: List[List[str]] = []
        self._bm25_instance = None

    def tokenize(self, text: str) -> List[str]:
        # Preserve technical identifiers, acronyms, and words, while filtering common stop words
        stopwords = {
            "what", "is", "the", "a", "an", "of", "in", "on", "at", "to", "for",
            "with", "by", "from", "was", "were", "are", "be", "been", "who", "how",
            "why", "when", "where", "which", "that", "this", "it", "do", "did", "does",
            "has", "had", "have", "tell", "explain", "about", "mentioned", "describe",
            "give", "show", "find", "pdf", "can", "could", "would", "should"
        }
        tokens = re.findall(r'[a-zA-Z0-9\-]+', text.lower())
        return [t for t in tokens if len(t) > 1 and t not in stopwords]

    def index_chunks(self, chunks: List[DocumentChunk]):
        self.chunks = chunks
        self.tokenized_corpus = [self.tokenize(c.text) for c in chunks]
        
        try:
            from rank_bm25 import BM25Okapi
            if self.tokenized_corpus:
                self._bm25_instance = BM25Okapi(self.tokenized_corpus)
            else:
                self._bm25_instance = None
        except Exception as e:
            print(f"[BM25Engine] rank_bm25 import error: {e}. Fallback term overlap active.")
            self._bm25_instance = None

    def search(self, query: str, top_k: int = 20, document_ids: Optional[List[str]] = None) -> List[DocumentChunk]:
        if not self.chunks:
            return []

        query_tokens = self.tokenize(query)
        if not query_tokens:
            return []

        # Filter indices by document_ids if provided
        filtered_indices = [
            i for i, c in enumerate(self.chunks)
            if document_ids is None or c.document_id in document_ids
        ]

        if not filtered_indices:
            return []

        scores: List[float] = []
        if self._bm25_instance:
            all_scores = self._bm25_instance.get_scores(query_tokens)
            scores = [float(all_scores[i]) for i in filtered_indices]
        else:
            # Fallback simple term frequency overlap scoring
            for i in filtered_indices:
                doc_tokens = self.tokenized_corpus[i]
                score = sum(doc_tokens.count(qt) for qt in query_tokens)
                scores.append(float(score))

        # Rank indices based on scores descending
        paired = sorted(
            zip(filtered_indices, scores),
            key=lambda x: x[1],
            reverse=True
        )

        matched_chunks: List[DocumentChunk] = []
        rank = 1
        for idx, score in paired:
            if score <= 0.0 and len(matched_chunks) >= top_k:
                break
            original_chunk = self.chunks[idx]
            # Copy chunk and attach BM25 metadata
            chunk_copy = DocumentChunk(
                chunk_id=original_chunk.chunk_id,
                document_id=original_chunk.document_id,
                document_name=original_chunk.document_name,
                page_number=original_chunk.page_number,
                text=original_chunk.text,
                section_heading=original_chunk.section_heading,
                char_count=original_chunk.char_count,
                bm25_rank=rank,
                bm25_score=round(score, 4),
                row_data=original_chunk.row_data
            )
            matched_chunks.append(chunk_copy)
            rank += 1
            if len(matched_chunks) >= top_k:
                break

        return matched_chunks
