"""
Relevance gate: retrieved != relevant.

Chroma uses hnsw:space=cosine. VectorStore converts cosine DISTANCE -> cosine
SIMILARITY via `1 - distance` (stored on DocumentChunk.vector_score).

Calibrated thresholds from actual measurements:
  Relevant (attendance query):        CE = +4.73,  cosine = 0.564
  Relevant (CV query, sparse doc):    CE = -5.99,  cosine = 0.390,  control_gap = 4.99
  Irrelevant (first president India): CE = -4.73,  cosine = 0.375,  control_gap = 6.48
  Irrelevant (capital of France):     CE = -8.54,  cosine = 0.220,  control_gap = 2.72

Acceptance rules (cross-encoder path), thresholds configurable via settings.GATE_*:
  1. CE >= GATE_CE_ACCEPT (0.0)                          -> clearly relevant, always accept
  2. user_scoped and CE >= GATE_CE_SCOPED_MIN (-8.5)     -> user explicitly chose this doc
  3. single-entity keyword hit and (CE >= GATE_CE_ENTITY_MIN (-8.0) or control_gap >= 3.0)
  4. control_gap >= GATE_CONTROL_GAP (4.7) AND cosine >= GATE_COSINE_STRONG (0.38)
  5. control_gap >= GATE_CONTROL_GAP_STRONG (6.5) AND cosine >= GATE_COSINE_SCOPED (0.20)

These thresholds were calibrated on a small hand-labelled query set; recalibrate
them (env vars) against your own documents for a production deployment.
"""
import re
from typing import List, Optional, Tuple
from app.models.schemas import DocumentChunk
from app.config import settings
from app.retrieval.bm25_search import STOPWORDS
import logging
logger = logging.getLogger(__name__)

_CONTROL_TEXT = (
    "This unrelated control passage discusses baking sourdough bread, "
    "tomato gardening, and bicycle repair. It does not answer the user question."
)

CE_ABSOLUTE_ACCEPT = settings.GATE_CE_ACCEPT
CE_SCOPED_MIN = settings.GATE_CE_SCOPED_MIN
CE_MIN_WITH_STRONG_COSINE = settings.GATE_CE_ENTITY_MIN
COSINE_STRONG = settings.GATE_COSINE_STRONG
COSINE_SCOPED = settings.GATE_COSINE_SCOPED
CE_CONTROL_GAP = settings.GATE_CONTROL_GAP
CE_CONTROL_GAP_STRONG = settings.GATE_CONTROL_GAP_STRONG
FALLBACK_MIN_SCORE = 0.3

INSUFFICIENT_ANSWER = (
    "I could not find this information in the provided dataset."
)


def insufficient_answer(query: str) -> str:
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



# Base stopwords (shared with BM25) plus words that are common in questions but say
# nothing about the topic, so they shouldn't count as a keyword match.
_COMMON_QUERY_WORDS = STOPWORDS | {
    "also", "any", "document", "even", "file", "first", "given", "into", "last", "like", "list",
    "made", "main", "make", "many", "mention", "more", "most", "much", "name", "names", "only",
    "other", "over", "provided", "role", "roles", "same", "says", "second", "some", "state",
    "such", "than", "their", "them", "then", "there", "these", "third", "those", "type", "types",
    "use", "useful", "uses", "very", "well", "written", "year", "years",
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

        # Rule 2: User explicitly chose this document — still reject totally unrelated passages
        if user_scoped:
            if ce >= CE_SCOPED_MIN:
                return True, f"user_scoped ce={ce:.4f} >= {CE_SCOPED_MIN}"
            # The cross-encoder under-scores long, mixed-topic chunks (e.g. a
            # "Who should apply / Stipend & Benefits" page). If the chunk
            # literally contains the query's key terms, it is in-scope evidence;
            # the answer verifier still checks whatever the LLM produces.
            if _has_keyword_match(query, chunk.text or ""):
                return True, f"user_scoped keyword_match ce={ce:.4f}"
            return False, f"user_scoped rejected: ce={ce:.4f} < {CE_SCOPED_MIN} (unrelated to query)"

        # Rule 3: Single technical entity query (e.g. LangGraph, FastAPI, MongoDB) with keyword match
        q_tokens = re.findall(r'[a-zA-Z0-9\-_]+', query.lower())
        meaningful_kw = [t for t in q_tokens if len(t) >= 4 and t not in _COMMON_QUERY_WORDS]
        has_kw = _has_keyword_match(query, chunk.text or "")
        gap = None if control_score is None else (ce - control_score)

        if has_kw and len(meaningful_kw) == 1 and (ce >= CE_MIN_WITH_STRONG_COSINE or (gap is not None and gap >= 3.0)):
            return True, f"entity_keyword_match ce={ce:.4f} gap={gap if gap is not None else 'n/a'}"

        # Rule 4: Strong CE gap over control AND strong cosine similarity
        if gap is not None and gap >= CE_CONTROL_GAP:
            if sim is not None and sim >= COSINE_STRONG:
                return True, (
                    f"ce={ce:.4f} cosine={sim:.4f} control_gap={gap:.4f} >= {CE_CONTROL_GAP}"
                )

        # Rule 5: Very large CE gap over control with modest cosine. Long multi-field rows
        # (a product with price, stock, warranty and notes) embed further from a short
        # question than a FAQ answer does, so cosine alone under-rates them.
        if gap is not None and gap >= CE_CONTROL_GAP_STRONG and sim is not None and sim >= COSINE_SCOPED:
            return True, f"ce={ce:.4f} cosine={sim:.4f} control_gap={gap:.4f} >= {CE_CONTROL_GAP_STRONG}"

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
            logger.info("[RELEVANCE GATE] No candidate chunks — insufficient evidence")
        return []

    use_ce = reranker._cross_encoder is not None
    control_score = _control_score(query, reranker) if use_ce and not user_scoped else None

    accepted: List[DocumentChunk] = []
    if settings.DEBUG_MODE:
        logger.info(
            f"[RELEVANCE GATE] query={query!r} candidates={len(chunks)} "
            f"control_ce={control_score} user_scoped={user_scoped}"
        )

    for chunk in chunks:
        ok, reason = _chunk_is_relevant(chunk, control_score, use_ce, user_scoped, query=query)
        if settings.DEBUG_MODE:
            snippet = (chunk.text or "")[:80].replace("\n", " ")
            logger.info(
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
        logger.info(
            f"[RELEVANCE GATE] decision="
            f"{'RELEVANT' if accepted else 'INSUFFICIENT_EVIDENCE'} "
            f"accepted={len(accepted)}"
        )
    return accepted
