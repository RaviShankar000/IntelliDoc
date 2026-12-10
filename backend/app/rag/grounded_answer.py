"""
Shared tail of every retrieval mode: relevance gate -> grounded generation -> verification.

Basic/Advanced/Agentic RAG implement these steps inline; Structure-Aware and RLM
modes select candidates differently and then hand off here, so every mode gets
the same hallucination safeguards and LLM options.
"""
import time
from typing import List, Optional
from app.llm.openrouter_client import FALLBACK_PROVIDER, FALLBACK_STATUS
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentChunk,
    RetrievalMode,
    RetrievalTraceStep,
    TechnicalDetails,
)
from app.rag.relevance_gate import select_relevant_evidence, insufficient_answer
from app.rag.answer_verifier import AnswerVerifier
from app.reranking import get_shared_reranker

_verifier = AnswerVerifier()


def answer_from_candidates(
    request: ChatRequest,
    candidates: List[DocumentChunk],
    llm_client,
    mode: RetrievalMode,
    trace_steps: List[RetrievalTraceStep],
    start_time: float,
    system_instruction: Optional[str] = None,
    top_k: int = 5,
) -> ChatResponse:
    reranker = get_shared_reranker()

    def _step(title: str, description: str, detail: dict) -> None:
        trace_steps.append(RetrievalTraceStep(
            step_number=len(trace_steps) + 1, title=title, description=description, detail=detail,
        ))

    reranked = reranker.rerank(request.query, candidates, top_k=max(top_k, 1))
    relevant = select_relevant_evidence(request.query, reranked, reranker, user_scoped=request.user_scoped)
    _step(
        "Rerank & Relevance Gate",
        f"Reranked {len(candidates)} candidates; {len(relevant)} passed the relevance gate.",
        {"candidates": len(candidates), "accepted": len(relevant)},
    )

    if not relevant:
        answer, citations, model, provider = insufficient_answer(request.query), [], "(skipped: no relevant evidence)", None
        ver = {"status": "Insufficient Evidence", "grounded": False, "reason": "No candidate passed the relevance gate."}
    else:
        answer, citations = llm_client.generate_answer(
            query=request.query,
            context_chunks=relevant,
            system_instruction=system_instruction,
            llm_provider=request.llm_provider,
            llm_model=request.llm_model,
            chat_history=request.chat_history,
        )
        model, provider = llm_client.last_used_model, llm_client.last_used_provider
        ver = _verifier.verify_answer(
            query=request.query,
            answer=answer,
            retrieved_chunks=relevant,
            citations=citations,
            requested_document_ids=request.document_ids,
        )
        if not ver["grounded"]:
            answer, citations, relevant = insufficient_answer(request.query), [], []
            ver = {**ver, "status": "Insufficient Evidence"}

    if provider == FALLBACK_PROVIDER and citations:
        ver = {**ver, "status": FALLBACK_STATUS}
    _step("Source Grounding Verification", f"Verification Status: {ver['status']}.", ver)

    return ChatResponse(
        query=request.query,
        answer=answer,
        retrieval_mode=mode,
        citations=citations,
        retrieved_chunks=relevant,
        technical_details=TechnicalDetails(
            user_query=request.query,
            reranked_top_count=len(relevant),
            llm_model=model,
            llm_provider=provider,
            verification_status=ver["status"],
            trace_steps=trace_steps,
            execution_time_ms=round((time.time() - start_time) * 1000, 2),
        ),
        grounding_status=ver["status"],
    )
