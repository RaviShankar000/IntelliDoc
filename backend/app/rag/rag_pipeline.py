import time
from typing import List, Optional
from app.models.schemas import (
    RetrievalMode,
    ChatRequest,
    ChatResponse,
    DocumentChunk,
    TechnicalDetails,
    RetrievalTraceStep
)
from app.retrieval import VectorStore, BM25SearchEngine, reciprocal_rank_fusion, ContextCompressor
from app.reranking import get_shared_reranker
from app.rag.query_transformer import QueryTransformer
from app.rag.answer_verifier import AnswerVerifier
from app.rag.relevance_gate import select_relevant_evidence, insufficient_answer, is_refusal_only
from app.llm import LLMClient
from app.llm.llm_client import FALLBACK_PROVIDER, FALLBACK_STATUS
from app.config import settings
import logging
logger = logging.getLogger(__name__)

def _debug(msg: str) -> None:
    if settings.DEBUG_MODE:
        logger.info(msg)

def _deduplicate_chunks(chunks: List[DocumentChunk]) -> List[DocumentChunk]:
    """
    Strictly deduplicates chunks by unique ID, stable key tuple, and normalized text hash.
    Ensures that identical or near-identical text from same or duplicate document uploads is not repeated.
    """
    unique_list: List[DocumentChunk] = []
    seen_keys = set()
    seen_hashes = set()

    for c in chunks:
        stable_key = (c.document_id, c.page_number, c.chunk_id)
        norm_text = " ".join((c.compressed_text or c.text or "").strip().lower().split())
        txt_hash = f"{c.document_name}_p{c.page_number}_{hash(norm_text)}"

        if stable_key in seen_keys or txt_hash in seen_hashes:
            continue

        seen_keys.add(stable_key)
        seen_hashes.add(txt_hash)
        unique_list.append(c)

    return unique_list

class RAGPipeline:
    def __init__(
        self,
        vector_store: VectorStore,
        bm25_engine: BM25SearchEngine
    ):
        self.vector_store = vector_store
        self.bm25_engine = bm25_engine
        self.query_transformer = QueryTransformer()
        self.reranker = get_shared_reranker()
        self.compressor = ContextCompressor()
        self.verifier = AnswerVerifier()
        self.llm_client = LLMClient()

    def _with_spelling_fixed(self, request: ChatRequest) -> ChatRequest:
        fixed = self.bm25_engine.correct_spelling(request.query)
        if fixed != request.query:
            _debug(f"[SPELLING] {request.query!r} -> {fixed!r}")
            return request.model_copy(update={"query": fixed})
        return request

    def run_basic_rag(self, request: ChatRequest) -> ChatResponse:
        """
        Basic Naive RAG pipeline: Query -> Vector Search -> LLM -> Answer + Citations.
        """
        start_time = time.time()
        self.llm_client.reset_usage()
        request = self._with_spelling_fixed(request)
        trace_steps: List[RetrievalTraceStep] = []

        # Step 1: Vector Search
        step_start = time.time()
        vector_chunks = self.vector_store.search(
            query=request.query,
            top_k=request.top_k,
            document_ids=request.document_ids
        )
        vector_chunks = _deduplicate_chunks(vector_chunks)
        if settings.DEBUG_MODE:
            logger.info(f"[VECTOR SEARCH] query={request.query!r} candidates={len(vector_chunks)}")
            for c in vector_chunks[:5]:
                logger.info(f"  cosine_sim={c.vector_score} {c.document_name} p{c.page_number}")
        trace_steps.append(RetrievalTraceStep(
            step_number=1,
            title="Vector Search (Basic RAG)",
            description=f"Retrieved {len(vector_chunks)} chunks via dense cosine similarity.",
            detail={"top_chunks_count": len(vector_chunks)}
        ))

        reranked = self.reranker.rerank(
            query=request.query,
            candidate_chunks=vector_chunks,
            top_k=len(vector_chunks)
        )
        relevant_chunks = select_relevant_evidence(
            request.query, reranked, self.reranker, user_scoped=request.user_scoped
        )
        relevant_chunks = _deduplicate_chunks(relevant_chunks)

        if not relevant_chunks:
            elapsed_ms = round((time.time() - start_time) * 1000, 2)
            return ChatResponse(
                query=request.query,
                answer=insufficient_answer(request.query),
                retrieval_mode=RetrievalMode.BASIC_RAG,
                citations=[],
                retrieved_chunks=[],
                technical_details=TechnicalDetails(
                    user_query=request.query,
                    vector_candidates_count=len(vector_chunks),
                    llm_model="(skipped: no relevant evidence)",
                    verification_status="Insufficient Evidence",
                    trace_steps=trace_steps,
                    execution_time_ms=elapsed_ms
                ),
                grounding_status="Insufficient Evidence"
            )

        # Step 2: Answer Generation (relevant evidence only)
        answer_text, citations = self.llm_client.generate_answer(
            query=request.query,
            context_chunks=relevant_chunks,
            llm_provider=request.llm_provider,
            llm_model=request.llm_model,
            chat_history=request.chat_history,
        )
        trace_steps.append(RetrievalTraceStep(
            step_number=2,
            title="LLM Answer Generation",
            description=f"Generated response using {self.llm_client.last_used_provider} ({self.llm_client.last_used_model}).",
            detail={"citations_count": len(citations)}
        ))

        grounding_status = "Supported"
        if self.llm_client.last_used_provider == FALLBACK_PROVIDER and not is_refusal_only(answer_text):
            grounding_status = FALLBACK_STATUS
        if is_refusal_only(answer_text):
            # The LLM looked at the rows and found nothing usable: don't show them as sources.
            citations, relevant_chunks, grounding_status = [], [], "Insufficient Evidence"

        elapsed_ms = round((time.time() - start_time) * 1000, 2)

        tech_details = TechnicalDetails(
            user_query=request.query,
            vector_candidates_count=len(vector_chunks),
            llm_model=self.llm_client.last_used_model,
            llm_provider=self.llm_client.last_used_provider,
            verification_status=grounding_status,
            trace_steps=trace_steps,
            execution_time_ms=elapsed_ms
        )

        return ChatResponse(
            query=request.query,
            answer=answer_text,
            retrieval_mode=RetrievalMode.BASIC_RAG,
            citations=citations,
            retrieved_chunks=relevant_chunks,
            technical_details=tech_details,
            grounding_status=grounding_status
        )

    def run_advanced_rag(self, request: ChatRequest) -> ChatResponse:
        """
        Advanced RAG pipeline:
        Query Transform -> Vector + BM25 Hybrid (RRF) -> Deduplicate -> Reranking -> Context Compression -> LLM -> Verification.
        """
        start_time = time.time()
        self.llm_client.reset_usage()
        request = self._with_spelling_fixed(request)
        trace_steps: List[RetrievalTraceStep] = []

        # Step 1: Query Transformation (with optional conversation history context)
        history_texts = [
            m.get("content", "")
            for m in (request.chat_history or [])
            if m.get("role") == "user" and m.get("content")
        ]
        transformed_query = self.query_transformer.transform_query(
            request.query,
            history_context=history_texts or None,
        )
        trace_steps.append(RetrievalTraceStep(
            step_number=1,
            title="Query Transformation",
            description=f"Transformed query for optimal retrieval precision.",
            detail={"original": request.query, "transformed": transformed_query}
        ))

        # Step 2: Vector Search
        vector_chunks = self.vector_store.search(
            query=transformed_query,
            top_k=20,
            document_ids=request.document_ids
        )
        vector_chunks = _deduplicate_chunks(vector_chunks)
        _debug(f"[VECTOR SEARCH]\n{len(vector_chunks)} candidates")
        trace_steps.append(RetrievalTraceStep(
            step_number=2,
            title="Vector Similarity Search",
            description=f"Retrieved top {len(vector_chunks)} dense semantic matches.",
            detail={"vector_candidates": len(vector_chunks)}
        ))

        # Step 3: BM25 Keyword Search
        bm25_chunks = self.bm25_engine.search(
            query=transformed_query,
            top_k=20,
            document_ids=request.document_ids
        )
        bm25_chunks = _deduplicate_chunks(bm25_chunks)
        _debug(f"[BM25]\n{len(bm25_chunks)} candidates")
        trace_steps.append(RetrievalTraceStep(
            step_number=3,
            title="BM25 Keyword Search",
            description=f"Retrieved top {len(bm25_chunks)} sparse exact keyword matches.",
            detail={"bm25_candidates": len(bm25_chunks)}
        ))

        # Step 4: Reciprocal Rank Fusion (RRF) with deduplication
        fused_chunks = reciprocal_rank_fusion(
            vector_results=vector_chunks,
            bm25_results=bm25_chunks,
            top_k=25,
            requested_document_ids=request.document_ids
        )
        fused_chunks = _deduplicate_chunks(fused_chunks)
        _debug(f"[RRF]\n{len(fused_chunks)} candidates")
        trace_steps.append(RetrievalTraceStep(
            step_number=4,
            title="Hybrid Rank Fusion (RRF)",
            description=f"Fused vector and keyword search pools into {len(fused_chunks)} candidates.",
            detail={"fused_count": len(fused_chunks)}
        ))

        # Step 5: Cross-Encoder Reranking + relevance gate
        top_k_rerank = min(request.top_k, len(fused_chunks))
        reranked_chunks = self.reranker.rerank(
            query=transformed_query,
            candidate_chunks=fused_chunks,
            top_k=top_k_rerank
        )
        if settings.DEBUG_MODE:
            logger.info(f"[RERANK] fused={len(fused_chunks)} reranked={len(reranked_chunks)}")
            for c in reranked_chunks[:5]:
                logger.info(
                    f"  rerank={c.rerank_score} cosine={c.vector_score} "
                    f"{c.document_name} p{c.page_number}"
                )

        reranked_chunks = select_relevant_evidence(
            transformed_query, reranked_chunks, self.reranker, user_scoped=request.user_scoped
        )
        reranked_chunks = _deduplicate_chunks(reranked_chunks)

        _debug(f"[RERANK]\n{len(reranked_chunks)} candidates")
        if request.document_ids:
            all_match = all(c.document_id in request.document_ids for c in reranked_chunks)
            status_char = "✓" if all_match else "✗"
            _debug(f"[VALIDATION]\nAll candidates belong to requested documents {status_char}")

        trace_steps.append(RetrievalTraceStep(
            step_number=5,
            title="Cross-Encoder Reranking",
            description=f"Reranked fused pool to top {len(reranked_chunks)} high-relevance unique chunks.",
            detail={"top_reranked_count": len(reranked_chunks)}
        ))

        # Step 6: Contextual Compression (skipped when evidence is insufficient)
        if not reranked_chunks:
            compressed_chunks = []
            answer_text = insufficient_answer(request.query)
            citations = []
            trace_steps.append(RetrievalTraceStep(
                step_number=6,
                title="Relevance Gate",
                description="No retrieved chunk was semantically relevant evidence for this question. Answer generation was skipped.",
                detail={"accepted_context": 0}
            ))
        else:
            compressed_chunks = self.compressor.compress_chunks(
                query=transformed_query,
                chunks=reranked_chunks
            )
            compressed_chunks = _deduplicate_chunks(compressed_chunks)
            trace_steps.append(RetrievalTraceStep(
                step_number=6,
                title="Contextual Compression",
                description=f"Stripped non-essential text sentences, leaving focused unique evidence.",
                detail={"compressed_chunks_count": len(compressed_chunks)}
            ))

            # Step 7: Answer Generation — relevant context only
            answer_text, citations = self.llm_client.generate_answer(
                query=transformed_query,
                context_chunks=compressed_chunks,
                llm_provider=request.llm_provider,
                llm_model=request.llm_model,
                chat_history=request.chat_history,
            )
        trace_steps.append(RetrievalTraceStep(
            step_number=7,
            title="Grounded Answer Generation",
            description=f"Synthesized response with inline bracketed citations.",
            detail={"citations_count": len(citations)}
        ))

        # Step 8: Verification Step
        ver_result = self.verifier.verify_answer(
            query=transformed_query,
            answer=answer_text,
            retrieved_chunks=compressed_chunks,
            citations=citations,
            requested_document_ids=request.document_ids
        )
        if not ver_result["grounded"]:
            citations = []
            compressed_chunks = []
            if "Contaminated" in ver_result["status"]:
                answer_text = insufficient_answer(request.query)
            if ver_result["status"] != "Insufficient Evidence":
                # User-facing badge: retrieved≠relevant, including empty / contaminated context
                ver_result = {
                    **ver_result,
                    "status": "Insufficient Evidence",
                    "grounded": False,
                }
            if "could not find" not in answer_text.lower() and "couldn't find" not in answer_text.lower() and "do not contain" not in answer_text.lower():
                answer_text = insufficient_answer(request.query)

        trace_steps.append(RetrievalTraceStep(
            step_number=8,
            title="Source Grounding Verification",
            description=f"Verification Status: {ver_result['status']}.",
            detail=ver_result
        ))

        if self.llm_client.last_used_provider == FALLBACK_PROVIDER and not is_refusal_only(answer_text):
            ver_result = {**ver_result, "status": FALLBACK_STATUS}

        elapsed_ms = round((time.time() - start_time) * 1000, 2)

        tech_details = TechnicalDetails(
            user_query=request.query,
            transformed_query=transformed_query,
            vector_candidates_count=len(vector_chunks),
            bm25_candidates_count=len(bm25_chunks),
            fused_candidates_count=len(fused_chunks),
            reranked_top_count=len(reranked_chunks),
            compressed_chunks_count=len(compressed_chunks),
            llm_model=self.llm_client.last_used_model,
            llm_provider=self.llm_client.last_used_provider,
            verification_status=ver_result["status"],
            trace_steps=trace_steps,
            execution_time_ms=elapsed_ms
        )

        return ChatResponse(
            query=request.query,
            answer=answer_text,
            retrieval_mode=RetrievalMode.ADVANCED_RAG,
            citations=citations,
            retrieved_chunks=compressed_chunks,
            technical_details=tech_details,
            grounding_status=ver_result["status"]
        )
