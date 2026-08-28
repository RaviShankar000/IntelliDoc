import math
from typing import List
from app.models.schemas import DocumentChunk
from app.config import settings

class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._cross_encoder = None
        try:
            from sentence_transformers import CrossEncoder
            self._cross_encoder = CrossEncoder(model_name)
        except Exception as e:
            print(f"[Reranker] CrossEncoder init notice ({e}). Using lightweight cross-scoring engine.")

    def rerank(self, query: str, candidate_chunks: List[DocumentChunk], top_k: int = 5) -> List[DocumentChunk]:
        """
        Reranks candidate chunks by evaluating the joint query-document representation.
        """
        if not candidate_chunks:
            return []

        if self._cross_encoder:
            try:
                pairs = [[query, c.text] for c in candidate_chunks]
                scores = self._cross_encoder.predict(pairs)
                for chunk, score in zip(candidate_chunks, scores):
                    chunk.rerank_score = round(float(score), 4)
                
                reranked = sorted(candidate_chunks, key=lambda x: x.rerank_score or 0.0, reverse=True)
                return reranked[:top_k]
            except Exception as ex:
                print(f"[Reranker] Neural prediction error: {ex}. Falling back to internal cross-scorer.")

        # Fallback term-density & exact match cross-scorer
        q_words = [w.lower() for w in query.split() if len(w) > 2]
        
        for chunk in candidate_chunks:
            text_lower = chunk.text.lower()
            match_count = sum(1 for w in q_words if w in text_lower)
            exact_phrase_bonus = 2.0 if query.lower() in text_lower else 0.0
            
            # Combine RRF score baseline + cross match bonus
            base_score = chunk.rrf_score if chunk.rrf_score else 0.5
            density = match_count / (len(q_words) or 1)
            final_score = base_score * 0.4 + density * 0.5 + exact_phrase_bonus * 0.1
            chunk.rerank_score = round(final_score, 4)

        reranked = sorted(candidate_chunks, key=lambda x: x.rerank_score or 0.0, reverse=True)
        return reranked[:top_k]
