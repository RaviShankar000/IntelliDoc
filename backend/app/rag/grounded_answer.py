"""
The part every retrieval mode shares once it has picked its evidence:
call the LLM with only that evidence, check the answer, and refuse if the
answer can't be traced back to the evidence.

Keeping this in one place means a fix to the refusal or verification rules
applies to Basic, Hybrid, Agentic, Structure-Aware and RLM mode alike.
"""
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.llm.llm_client import FALLBACK_PROVIDER, FALLBACK_STATUS, SKIPPED_LLM_MODEL
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    Citation,
    DocumentChunk,
    RetrievalMode,
    RetrievalTraceStep,
    TechnicalDetails,
)
from app.rag.answer_verifier import AnswerVerifier
from app.rag.relevance_gate import insufficient_answer, select_relevant_evidence
from app.reranking import get_shared_reranker

_verifier = AnswerVerifier()


@dataclass
class GroundedAnswer:
    answer: str
    citations: List[Citation]
    evidence: List[DocumentChunk]  # rows shown as sources (empty when refused)
    status: str
    verification: Dict[str, Any] = field(default_factory=dict)
    llm_model: str = SKIPPED_LLM_MODEL
    llm_provider: Optional[str] = None
    refusal_reason: Optional[str] = None


REASON_NO_MATCH = "No row in the dataset matched this question closely enough, so the model wasn't asked."
REASON_NOT_IN_ROWS = "Some rows looked related, but none of them contains this answer."
REASON_UNTRACEABLE = "The model's answer couldn't be traced back to the retrieved rows, so it was withheld."
REASON_OTHER_DOCUMENT = "The answer relied on rows outside the selected document, so it was withheld."


def _refusal_reason(verification_status: str) -> str:
    if "Contaminated" in verification_status:
        return REASON_OTHER_DOCUMENT
    if verification_status.startswith("Rejected"):
        return REASON_UNTRACEABLE
    return REASON_NOT_IN_ROWS


def generate_grounded_answer(
    query: str,
    evidence: List[DocumentChunk],
    request: ChatRequest,
    llm_client,
    system_instruction: Optional[str] = None,
) -> GroundedAnswer:
    """Answer `query` from `evidence` only, or return the refusal.

    - no evidence: refuse without calling the LLM;
    - answer fails verification (fake/missing citation, wrong document, or the LLM
      itself refused): replace it with the exact refusal sentence;
    - LLM unavailable (offline fallback): keep the rows but label them unverified.
    """
    if not evidence:
        return GroundedAnswer(
            answer=insufficient_answer(query),
            citations=[],
            evidence=[],
            status="Insufficient Evidence",
            verification={"status": "Insufficient Evidence", "grounded": False,
                          "reason": "No retrieved row passed the relevance gate."},
            refusal_reason=REASON_NO_MATCH,
        )

    answer, citations = llm_client.generate_answer(
        query=query,
        context_chunks=evidence,
        system_instruction=system_instruction,
        llm_provider=request.llm_provider,
        llm_model=request.llm_model,
        chat_history=request.chat_history,
    )
    verification = _verifier.verify_answer(
        query=query,
        answer=answer,
        retrieved_chunks=evidence,
        citations=citations,
        requested_document_ids=request.document_ids,
    )
    status = verification["status"]
    refusal_reason = None
    if not verification["grounded"]:
        refusal_reason = _refusal_reason(status)
        answer, citations, evidence, status = insufficient_answer(query), [], [], "Insufficient Evidence"
    elif llm_client.last_used_provider == FALLBACK_PROVIDER:
        status = FALLBACK_STATUS

    return GroundedAnswer(
        answer=answer,
        citations=citations,
        evidence=evidence,
        status=status,
        verification=verification,
        llm_model=llm_client.last_used_model,
        llm_provider=llm_client.last_used_provider,
        refusal_reason=refusal_reason,
    )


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
    """Rerank + relevance gate + grounded answer, for modes that pick candidates
    their own way (Structure-Aware, RLM)."""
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

    result = generate_grounded_answer(request.query, relevant, request, llm_client, system_instruction)
    _step("Source Grounding Verification", f"Verification Status: {result.status}.", result.verification)

    return ChatResponse(
        query=request.query,
        answer=result.answer,
        retrieval_mode=mode,
        citations=result.citations,
        retrieved_chunks=result.evidence,
        technical_details=TechnicalDetails(
            user_query=request.query,
            reranked_top_count=len(relevant),
            llm_model=result.llm_model,
            llm_provider=result.llm_provider,
            verification_status=result.status,
            trace_steps=trace_steps,
            execution_time_ms=round((time.time() - start_time) * 1000, 2),
        ),
        grounding_status=result.status,
        refusal_reason=result.refusal_reason,
    )
