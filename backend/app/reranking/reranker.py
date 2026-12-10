import re
import threading
from typing import List, Optional, Set
from app.models.schemas import DocumentChunk
from app.config import settings

class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._cross_encoder = None
        from app.retrieval.onnx_models import use_onnx_backend
        if use_onnx_backend():
            try:
                from app.retrieval.onnx_models import OnnxCrossEncoder
                self._cross_encoder = OnnxCrossEncoder(model_name)
                print(f"[Reranker] {model_name} via ONNX Runtime (no PyTorch).")
                return
            except Exception as e:
                print(f"[Reranker] ONNX cross-encoder init notice ({e}). Trying sentence-transformers.")
        try:
            from sentence_transformers import CrossEncoder
            self._cross_encoder = CrossEncoder(model_name)
        except Exception as e:
            print(f"[Reranker] CrossEncoder init notice ({e}). Using lightweight cross-scoring engine.")

    def rerank(self, query: str, candidate_chunks: List[DocumentChunk], top_k: int = 5) -> List[DocumentChunk]:
        """
        Reranks candidate chunks by evaluating joint query-document representation,
        incorporating section structure signals, and removing duplicate content.
        """
        if not candidate_chunks:
            return []

        # Deduplicate incoming candidates by stable key and normalized text hash
        unique_candidates: List[DocumentChunk] = []
        seen_keys: Set[tuple] = set()
        seen_hashes: Set[str] = set()

        for c in candidate_chunks:
            stable_key = (c.document_id, c.page_number, c.chunk_id)
            norm_text = re.sub(r'\s+', ' ', (c.text or '').strip().lower())
            txt_hash = f"{c.document_name}_p{c.page_number}_{hash(norm_text)}"

            if stable_key in seen_keys or txt_hash in seen_hashes:
                continue

            seen_keys.add(stable_key)
            seen_hashes.add(txt_hash)
            # Score a copy: callers may pass shared registry chunks, and concurrent
            # requests must not overwrite each other's rerank_score.
            unique_candidates.append(c.model_copy())

        q_lower = query.lower()
        
        # Section keywords to look for in query
        section_intent_boost = {
            'projects': ['project', 'projects', 'academic project', 'personal project', 'system', 'built'],
            'technical skills': ['skill', 'skills', 'language', 'languages', 'programming', 'technology', 'technologies', 'stack', 'tools', 'database', 'framework'],
            'education': ['education', 'college', 'university', 'degree', 'qualification', 'qualifications', 'cgpa', 'gpa', 'b.tech', 'academic'],
            'experience': ['experience', 'internship', 'intern', 'work', 'employment', 'company', 'role'],
            'certifications': ['certification', 'certifications', 'certificate', 'course', 'training']
        }

        if self._cross_encoder:
            try:
                pairs = [[query, c.text] for c in unique_candidates]
                scores = self._cross_encoder.predict(pairs)
                for chunk, score in zip(unique_candidates, scores):
                    final_score = float(score)
                    
                    # Section heading alignment bonus
                    if chunk.section_heading:
                        h_lower = chunk.section_heading.lower()
                        for sec_name, intent_words in section_intent_boost.items():
                            if any(w in h_lower for w in [sec_name] + intent_words[:2]):
                                if any(w in q_lower for w in intent_words):
                                    final_score += 3.5  # Significant boost for exact section match
                                    break
                    
                    chunk.rerank_score = round(final_score, 4)
                
                reranked = sorted(unique_candidates, key=lambda x: x.rerank_score or -999.0, reverse=True)
                return reranked[:top_k]
            except Exception as ex:
                print(f"[Reranker] Neural prediction error: {ex}. Falling back to internal cross-scorer.")

        # Fallback term-density & exact match cross-scorer
        q_words = [w.lower() for w in re.findall(r'[a-zA-Z0-9\-]+', query) if len(w) > 2]
        
        for chunk in unique_candidates:
            text_lower = chunk.text.lower()
            match_count = sum(1 for w in q_words if w in text_lower)
            exact_phrase_bonus = 2.0 if query.lower() in text_lower else 0.0
            
            # Heading bonus
            heading_bonus = 0.0
            if chunk.section_heading:
                h_lower = chunk.section_heading.lower()
                for sec_name, intent_words in section_intent_boost.items():
                    if any(w in h_lower for w in [sec_name] + intent_words[:2]):
                        if any(w in q_lower for w in intent_words):
                            heading_bonus = 2.5
                            break

            # Combine RRF score baseline + cross match bonus + heading bonus
            base_score = chunk.rrf_score if chunk.rrf_score else 0.5
            density = match_count / (len(q_words) or 1)
            final_score = base_score * 0.3 + density * 0.4 + exact_phrase_bonus * 0.1 + heading_bonus
            chunk.rerank_score = round(final_score, 4)

        reranked = sorted(unique_candidates, key=lambda x: x.rerank_score or -999.0, reverse=True)
        return reranked[:top_k]


_shared_reranker: Optional[Reranker] = None
_shared_lock = threading.Lock()


def get_shared_reranker() -> Reranker:
    """Process-wide reranker so the cross-encoder model is loaded into RAM once."""
    global _shared_reranker
    if _shared_reranker is None:
        with _shared_lock:
            if _shared_reranker is None:
                _shared_reranker = Reranker()
    return _shared_reranker
