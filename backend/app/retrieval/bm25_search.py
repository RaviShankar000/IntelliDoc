import difflib
import re
import threading
from typing import List, Optional, Tuple, Any
from app.models.schemas import DocumentChunk
import logging
logger = logging.getLogger(__name__)

STOPWORDS = {
    "what", "is", "the", "a", "an", "of", "in", "on", "at", "to", "for",
    "with", "by", "from", "was", "were", "are", "be", "been", "who", "how",
    "why", "when", "where", "which", "that", "this", "it", "do", "did", "does",
    "has", "had", "have", "tell", "explain", "about", "mentioned", "describe",
    "give", "show", "find", "pdf", "can", "could", "would", "should"
}


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens, keeping technical identifiers (e.g. ERR-404) and dropping stop words."""
    tokens = re.findall(r'[a-zA-Z0-9\-]+', (text or "").lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


class BM25SearchEngine:
    """
    In-memory BM25 index.

    The index is held as one immutable snapshot tuple (chunks, tokenized_corpus, bm25)
    that is replaced in a single assignment, so a search running while another
    thread re-indexes always sees a consistent corpus/score pairing.
    """

    def __init__(self):
        self._snapshot: Tuple[List[DocumentChunk], List[List[str]], Any] = ([], [], None)
        self._write_lock = threading.Lock()

    # Read-only views kept for backwards compatibility
    @property
    def chunks(self) -> List[DocumentChunk]:
        return self._snapshot[0]

    @property
    def tokenized_corpus(self) -> List[List[str]]:
        return self._snapshot[1]

    def tokenize(self, text: str) -> List[str]:
        return tokenize(text)

    def correct_spelling(self, query: str) -> str:
        """Fix obvious typos ("attendnce" -> "attendance") using the indexed text as the dictionary.

        Conservative on purpose so real out-of-dataset words are not "corrected" into
        dataset words (which would make a refusal turn into a wrong answer): only words
        of 4+ letters that don't occur in the data, matched to a dataset word with the
        same first letter, a similar length and a similarity of at least 0.88.
        """
        vocab = {t for doc in self.tokenized_corpus for t in doc if t.isalpha()}
        if not vocab:
            return query

        def fix(match):
            word = match.group(0)
            low = word.lower()
            if len(low) < 4 or low in vocab or low in STOPWORDS:
                return word
            candidates = [
                v for v in vocab
                if v[0] == low[0] and abs(len(v) - len(low)) <= 2
                # "charge" vs "charger", "book" vs "books": a different word form, not a typo
                and not (v.startswith(low) or low.startswith(v))
            ]
            best = difflib.get_close_matches(low, candidates, n=1, cutoff=0.88)
            return best[0] if best else word

        return re.sub(r"[A-Za-z]+", fix, query)

    def index_chunks(self, chunks: List[DocumentChunk]):
        chunks = list(chunks)
        tokenized = [tokenize(c.text) for c in chunks]
        bm25 = None
        try:
            from rank_bm25 import BM25Okapi
            if tokenized:
                bm25 = BM25Okapi(tokenized)
        except Exception as e:
            logger.warning(f"[BM25Engine] rank_bm25 import error: {e}. Fallback term overlap active.")
        with self._write_lock:
            self._snapshot = (chunks, tokenized, bm25)

    def search(self, query: str, top_k: int = 20, document_ids: Optional[List[str]] = None) -> List[DocumentChunk]:
        chunks, tokenized_corpus, bm25 = self._snapshot  # consistent local view
        if not chunks:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        allowed = set(document_ids) if document_ids is not None else None
        filtered_indices = [
            i for i, c in enumerate(chunks)
            if allowed is None or c.document_id in allowed
        ]
        if not filtered_indices:
            return []

        if bm25 is not None:
            all_scores = bm25.get_scores(query_tokens)
            scores = [float(all_scores[i]) for i in filtered_indices]
        else:
            scores = []
            for i in filtered_indices:
                doc_tokens = tokenized_corpus[i]
                scores.append(float(sum(doc_tokens.count(qt) for qt in query_tokens)))

        paired = sorted(zip(filtered_indices, scores), key=lambda x: x[1], reverse=True)

        matched_chunks: List[DocumentChunk] = []
        for rank, (idx, score) in enumerate(paired[:top_k], start=1):
            chunk_copy = chunks[idx].model_copy(update={
                "bm25_rank": rank,
                "bm25_score": round(score, 4),
            })
            matched_chunks.append(chunk_copy)

        return matched_chunks
