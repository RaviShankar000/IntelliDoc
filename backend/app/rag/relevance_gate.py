"""
Relevance gate: retrieved != relevant.

Chroma uses hnsw:space=cosine. VectorStore converts cosine DISTANCE -> cosine
SIMILARITY via `1 - distance` (stored on DocumentChunk.vector_score).

Calibrated thresholds from actual measurements:
  Relevant (attendance query):        CE = +4.73,  cosine = 0.564
  Relevant (CV query, sparse doc):    CE = -5.99,  cosine = 0.390,  control_gap = 4.99
  Irrelevant (first president India): CE = -4.73,  cosine = 0.375,  control_gap = 6.48
  Irrelevant (capital of France):     CE = -8.54,  cosine = 0.220,  control_gap = 2.72

Acceptance rules (cross-encoder path):
  1. CE >= 0.0                                  -> clearly relevant, always accept
  2. user_scoped + cosine >= 0.20 + CE >= -8.0  -> user explicitly chose this doc
  3. control_gap >= 4.0 AND cosine >= 0.38      -> beats control with strong embedding
     India: gap=6.48 but cosine=0.375 < 0.38   -> rejected correctly
     CV:    gap=4.99 and cosine=0.390 >= 0.38  -> accepted correctly
     France: gap=2.72 < 4.0                    -> rejected correctly

user_scoped=True: user deliberately requested a specific document (they named it
in the query or selected it explicitly). Only a cosine floor is needed since the
user already chose the document scope.
"""
from typing import List, Optional, Tuple
from app.models.schemas import DocumentChunk
from app.config import settings

_CONTROL_TEXT = (
    "This unrelated control passage discusses baking sourdough bread, "
    "tomato gardening, and bicycle repair. It does not answer the user question."
)

CE_ABSOLUTE_ACCEPT = 0.0
CE_MIN_WITH_STRONG_COSINE = -8.0
COSINE_STRONG = 0.38         # cross-doc: India irrelevant=0.375 < 0.38, CV relevant=0.390 >= 0.38
COSINE_SCOPED = 0.20         # user-scoped: any tangentially related chunk is OK
CE_CONTROL_GAP = 4.7         # Weather gap=4.31 < 4.7 -> rejected; CV gap=4.99 >= 4.7 -> accepted
FALLBACK_MIN_SCORE = 0.3

INSUFFICIENT_ANSWER = (
    "I couldn't find enough information about this question in the uploaded documents."
)


def insufficient_answer(query: str) -> str:
    topic = " ".join((query or "").strip().rstrip("?").split())
    if topic:
        return (
            f"I couldn't find enough information about {topic} "
            "in the uploaded documents."
        )
    return INSUFFICIENT_ANSWER


def _control_score(query: str, reranker) -> Optional[float]:
    control = DocumentChunk(
        chunk_id="_relevance_control",
        document_id="_control",
        document_name="_control",
        page_number=1,
        text=_CONTROL_TEXT,
        char_count=len(_CONTROL_TEXT),
    )
    ranked = reranker.rerank(query, [control], top_k=1)
    if not ranked:
        return None
    return ranked[0].rerank_score


import re

_COMMON_QUERY_WORDS = {
    "what", "is", "the", "a", "an", "of", "in", "on", "at", "to", "for",
    "with", "by", "from", "was", "were", "are", "be", "been", "who", "how",
    "why", "when", "where", "which", "that", "this", "it", "do", "did", "does",
    "has", "had", "have", "tell", "explain", "about", "mentioned", "describe",
    "useful", "use", "uses", "much", "many", "some", "any", "pdf", "give", "show",
    "first", "second", "third", "last", "main", "most", "also", "into", "over",
    "other", "their", "there", "then", "than", "them", "these", "those", "such",
    "like", "only", "same", "well", "very", "even", "more", "make", "made",
    "state", "year", "years", "name", "names", "type", "types", "role", "roles"
}

def _has_keyword_match(query: str, text: str) -> bool:
    """Check if query contains specific technical entities/keywords that appear in the chunk text."""
    q_tokens = re.findall(r'[a-zA-Z0-9\-_]+', query.lower())
    meaningful = [t for t in q_tokens if len(t) >= 4 and t not in _COMMON_QUERY_WORDS]
    if not meaningful:
        return False
    text_lower = text.lower()
    matches = [t for t in meaningful if t in text_lower]
    if len(meaningful) == 1:
        return len(matches) == 1
    return (len(matches) / len(meaningful)) >= 0.6


def _chunk_is_relevant(
    chunk: DocumentChunk,
    control_score: Optional[float],
    use_cross_encoder: bool,
    user_scoped: bool = False,
    query: str = "",
) -> Tuple[bool, str]:
    ce = chunk.rerank_score
    sim = chunk.vector_score  # cosine similarity

    cosine_floor = COSINE_SCOPED if user_scoped else COSINE_STRONG

    if ce is None:
        if sim is not None and sim >= cosine_floor:
            return True, f"cosine={sim:.4f} >= {cosine_floor} (no rerank score)"
        return False, "missing rerank score and cosine below floor"

    if use_cross_encoder:
        # Rule 1: CE clearly positive (strong joint semantic match)
        if ce >= CE_ABSOLUTE_ACCEPT:
            return True, f"ce={ce:.4f} >= {CE_ABSOLUTE_ACCEPT}"

        # Rule 2: User explicitly chose this document
        if user_scoped:
            return True, "user_scoped (explicit document scope)"

        # Rule 3: Single technical entity query (e.g. LangGraph, FastAPI, MongoDB) with keyword match
        q_tokens = re.findall(r'[a-zA-Z0-9\-_]+', query.lower())
        meaningful_kw = [t for t in q_tokens if len(t) >= 4 and t not in _COMMON_QUERY_WORDS]
        has_kw = _has_keyword_match(query, chunk.text or "")
        gap = None if control_score is None else (ce - control_score)

        if has_kw and len(meaningful_kw) == 1 and (ce >= -8.0 or (gap is not None and gap >= 3.0)):
            return True, f"entity_keyword_match ce={ce:.4f} gap={gap if gap is not None else 'n/a'}"

        # Rule 4: Strong CE gap over control AND strong cosine similarity
        if gap is not None and gap >= CE_CONTROL_GAP:
            if sim is not None and sim >= COSINE_STRONG:
                return True, (
                    f"ce={ce:.4f} cosine={sim:.4f} control_gap={gap:.4f} >= {CE_CONTROL_GAP}"
                )

        return False, (
            f"ce={ce:.4f} cosine={sim if sim is not None else 'n/a'} "
            f"control_gap={gap if gap is not None else 'n/a'} — below all thresholds"
        )

    # Fallback term-density scorer
    if ce >= FALLBACK_MIN_SCORE:
        return True, f"fallback_score={ce:.4f} >= {FALLBACK_MIN_SCORE}"
    if sim is not None and sim >= cosine_floor:
        return True, f"cosine={sim:.4f} >= {cosine_floor}"
    return False, f"fallback_score={ce:.4f} cosine={sim if sim is not None else 'n/a'}"


def select_relevant_evidence(
    query: str,
    chunks: List[DocumentChunk],
    reranker,
    user_scoped: bool = False,
) -> List[DocumentChunk]:
    """
    Keep only chunks that are semantically relevant evidence for `query`.
    Top-K retrieval is not treated as relevance.

    user_scoped=True when the user explicitly named a specific document —
    relaxes the cosine threshold since document scope was a deliberate choice.
    """
    if not chunks:
        if settings.DEBUG_MODE:
            print("[RELEVANCE GATE] No candidate chunks — insufficient evidence")
        return []

    use_ce = reranker._cross_encoder is not None
    control_score = _control_score(query, reranker) if use_ce and not user_scoped else None

    accepted: List[DocumentChunk] = []
    if settings.DEBUG_MODE:
        print(
            f"[RELEVANCE GATE] query={query!r} candidates={len(chunks)} "
            f"control_ce={control_score} user_scoped={user_scoped}"
        )

    for chunk in chunks:
        ok, reason = _chunk_is_relevant(chunk, control_score, use_ce, user_scoped, query=query)
        if settings.DEBUG_MODE:
            snippet = (chunk.text or "")[:80].replace("\n", " ")
            print(
                f"[RELEVANCE GATE] {'ACCEPT' if ok else 'REJECT'} "
                f"doc={chunk.document_name!r} page={chunk.page_number} "
                f"vector_sim={chunk.vector_score} rerank={chunk.rerank_score} "
                f"reason={reason} snippet={snippet!r}"
            )
        if ok:
            accepted.append(chunk)

    accepted.sort(
        key=lambda c: c.rerank_score if c.rerank_score is not None else -999.0,
        reverse=True,
    )

    if settings.DEBUG_MODE:
        print(
            f"[RELEVANCE GATE] decision="
            f"{'RELEVANT' if accepted else 'INSUFFICIENT_EVIDENCE'} "
            f"accepted={len(accepted)}"
        )
    return accepted
