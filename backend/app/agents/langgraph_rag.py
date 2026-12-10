import time
import re
from typing import List, Dict, Any, Optional, TypedDict
from app.models.schemas import (
    RetrievalMode,
    ChatRequest,
    ChatResponse,
    DocumentChunk,
    Citation,
    TechnicalDetails,
    RetrievalTraceStep
)
from app.retrieval import VectorStore, BM25SearchEngine, reciprocal_rank_fusion, ContextCompressor
from app.reranking import get_shared_reranker
from app.retrieval.bm25_search import tokenize
from app.config import settings
from app.rag.answer_verifier import AnswerVerifier
from app.rag.relevance_gate import select_relevant_evidence, CE_ABSOLUTE_ACCEPT
from app.llm import OpenRouterLLMClient, EXACT_REFUSAL_MESSAGE
from app.llm.openrouter_client import FALLBACK_PROVIDER, FALLBACK_STATUS

# Define LangGraph Agent State
class AgentState(TypedDict):
    user_query: str
    transformed_query: str
    sub_queries: List[str]
    retrieved_chunks: List[DocumentChunk]
    reranked_chunks: List[DocumentChunk]
    compressed_context: List[DocumentChunk]
    answer: str
    citations: List[Citation]
    verification_status: str
    iteration_count: int
    max_iterations: int
    is_complex: bool
    trace_steps: List[RetrievalTraceStep]
    document_ids: Optional[List[str]]
    user_scoped: bool
    llm_provider: Optional[str]
    llm_model: Optional[str]
    chat_history: Optional[List[Dict[str, str]]]

class AgenticRAGGraph:
    def __init__(
        self,
        vector_store: VectorStore,
        bm25_engine: BM25SearchEngine
    ):
        self.vector_store = vector_store
        self.bm25_engine = bm25_engine
        self.reranker = get_shared_reranker()
        self.compressor = ContextCompressor()
        self.verifier = AnswerVerifier()
        self.llm_client = OpenRouterLLMClient()

    def run(self, request: ChatRequest) -> ChatResponse:
        """
        Executes the agentic workflow (LangGraph-style state machine, implemented without the langgraph package).
        """
        start_time = time.time()
        self.llm_client.reset_usage()
        fixed_query = self.bm25_engine.correct_spelling(request.query)
        if fixed_query != request.query:
            request = request.model_copy(update={"query": fixed_query})
        
        # Initial State
        state: AgentState = {
            "user_query": request.query,
            "transformed_query": request.query,
            "sub_queries": [],
            "retrieved_chunks": [],
            "reranked_chunks": [],
            "compressed_context": [],
            "answer": "",
            "citations": [],
            "verification_status": "Pending",
            "iteration_count": 0,
            "max_iterations": max(1, settings.MAX_AGENT_ITERATIONS),
            "is_complex": False,
            "trace_steps": [],
            "document_ids": request.document_ids,
            "user_scoped": request.user_scoped,
            "llm_provider": request.llm_provider,
            "llm_model": request.llm_model,
            "chat_history": request.chat_history,
        }

        # Step 1: Analyze Query Node
        state = self._node_analyze_query(state)

        # Step 2: Decompose Query if Complex Node
        if state["is_complex"]:
            state = self._node_decompose_query(state)
        else:
            state["sub_queries"] = [state["user_query"]]

        # Step 3: Multi-step Iterative Retrieval Loop
        while state["iteration_count"] < state["max_iterations"]:
            state["iteration_count"] += 1

            # Retrieve & Rerank Node (candidate depth widens on each retry)
            state = self._node_retrieve_and_rerank(state)

            # Check Context Sufficiency Node
            is_enough = self._node_check_context(state)
            if is_enough or state["iteration_count"] >= state["max_iterations"]:
                break

            # Re-plan: add a genuinely different query variant for the next pass.
            if not self._node_replan(state):
                break  # nothing new to try; another identical pass would not help

        # Step 4: Context Compression Node
        state = self._node_compress_context(state)

        # Step 5: Generate Answer Node
        state = self._node_generate_answer(state)

        # Step 6: Verify Answer Node
        state = self._node_verify_answer(state)

        elapsed_ms = round((time.time() - start_time) * 1000, 2)

        tech_details = TechnicalDetails(
            user_query=request.query,
            transformed_query=state["transformed_query"],
            sub_queries=state["sub_queries"],
            vector_candidates_count=len(state["retrieved_chunks"]),
            bm25_candidates_count=len(state["retrieved_chunks"]),
            fused_candidates_count=len(state["retrieved_chunks"]),
            reranked_top_count=len(state["reranked_chunks"]),
            compressed_chunks_count=len(state["compressed_context"]),
            llm_model=self.llm_client.last_used_model,
            llm_provider=self.llm_client.last_used_provider,
            verification_status=state["verification_status"],
            trace_steps=state["trace_steps"],
            execution_time_ms=elapsed_ms
        )

        return ChatResponse(
            query=request.query,
            answer=state["answer"],
            retrieval_mode=RetrievalMode.AGENTIC_RAG,
            citations=state["citations"],
            retrieved_chunks=state["compressed_context"],
            technical_details=tech_details,
            grounding_status=(
                state["verification_status"] if state["verification_status"] == FALLBACK_STATUS
                else f"Agentic Grounded ({state['verification_status']})"
            )
        )

    def _node_analyze_query(self, state: AgentState) -> AgentState:
        q = state["user_query"].lower()
        # Detect complex query markers (comparisons, multi-part questions, 'and', 'reasons', 'compare')
        is_complex = any(k in q for k in ["compare", "difference", "and what were", "between", "reasons for", "multi-year", "q1 and q3"]) or len(q.split()) > 10
        state["is_complex"] = is_complex

        state["trace_steps"].append(RetrievalTraceStep(
            step_number=len(state["trace_steps"]) + 1,
            title="Agent: Analyze Query",
            description=f"Evaluated query complexity: {'Complex Multi-part' if is_complex else 'Standard Single-focus'}.",
            detail={"is_complex": is_complex}
        ))
        return state

    def _node_decompose_query(self, state: AgentState) -> AgentState:
        q = state["user_query"]
        sub_qs = []

        if "compare" in q.lower() or "and" in q.lower():
            # Extract distinct sub-questions
            parts = re.split(r'\band\b|\bversus\b|\bcompare\b', q, flags=re.IGNORECASE)
            for p in parts:
                clean_p = p.strip()
                if len(clean_p) > 3:
                    sub_qs.append(f"Details on {clean_p}")
        
        if not sub_qs:
            sub_qs = [q, f"Main reasons and background for {q}"]

        state["sub_queries"] = sub_qs
        state["trace_steps"].append(RetrievalTraceStep(
            step_number=len(state["trace_steps"]) + 1,
            title="Agent: Query Decomposition",
            description=f"Decomposed complex query into {len(sub_qs)} targeted sub-queries.",
            detail={"sub_queries": sub_qs}
        ))
        return state

    def _node_replan(self, state: AgentState) -> bool:
        """
        Adds one new retrieval variant per retry:
          retry 1 -> keyword-only form of the question (helps BM25 / exact terms)
          retry 2 -> individual key terms, which can surface sections that use
                     only one of the words
        Returns False when no new variant can be produced.
        """
        keywords = [t for t in tokenize(state["user_query"]) if len(t) > 2]
        existing = {q.lower() for q in state["sub_queries"]}
        candidates = []
        if keywords:
            candidates.append(" ".join(keywords))
            candidates.extend(keywords)
        for cand in candidates:
            if cand.lower() not in existing:
                state["sub_queries"].append(cand)
                state["trace_steps"].append(RetrievalTraceStep(
                    step_number=len(state["trace_steps"]) + 1,
                    title="Agent: Re-plan Retrieval",
                    description=f"Evidence insufficient; adding query variant '{cand}' and widening the candidate pool.",
                    detail={"new_sub_query": cand}
                ))
                return True
        return False

    def _node_retrieve_and_rerank(self, state: AgentState) -> AgentState:
        all_retrieved: Dict[str, DocumentChunk] = {}
        depth = 15 * state["iteration_count"]

        for sub_q in state["sub_queries"]:
            vec_res = self.vector_store.search(sub_q, top_k=depth, document_ids=state["document_ids"])
            bm_res = self.bm25_engine.search(sub_q, top_k=depth, document_ids=state["document_ids"])
            fused = reciprocal_rank_fusion(
                vec_res,
                bm_res,
                top_k=depth,
                requested_document_ids=state["document_ids"]
            )

            for c in fused:
                all_retrieved.setdefault(c.chunk_id, c)

        candidate_pool = list(all_retrieved.values())
        state["retrieved_chunks"] = candidate_pool

        # Rerank combined evidence pool against the original question
        reranked = self.reranker.rerank(
            query=state["user_query"],
            candidate_chunks=candidate_pool,
            top_k=6
        )

        # Calibrated Relevance Gate (consistent with Basic & Advanced RAG)
        reranked = select_relevant_evidence(
            state["user_query"],
            reranked,
            self.reranker,
            user_scoped=state.get("user_scoped", False),
        )

        state["reranked_chunks"] = reranked

        state["trace_steps"].append(RetrievalTraceStep(
            step_number=len(state["trace_steps"]) + 1,
            title=f"Agent: Retrieve & Rerank (Iter {state['iteration_count']})",
            description=f"Collected {len(candidate_pool)} chunks across {len(state['sub_queries'])} sub-queries (depth {depth}) and kept {len(reranked)} relevant.",
            detail={"pool_size": len(candidate_pool), "reranked_size": len(reranked), "depth": depth}
        ))
        return state

    def _node_check_context(self, state: AgentState) -> bool:
        if not state["reranked_chunks"]:
            sufficient, top_score = False, None
        else:
            top_score = state["reranked_chunks"][0].rerank_score or 0.0
            # Cross-encoder scores are logits (~ -10..+10): a non-negative top score
            # is a confident match. The term-density fallback scorer is 0..~3.
            strong = CE_ABSOLUTE_ACCEPT if self.reranker._cross_encoder is not None else 0.4
            sufficient = top_score >= strong or len(state["reranked_chunks"]) >= 2

        state["trace_steps"].append(RetrievalTraceStep(
            step_number=len(state["trace_steps"]) + 1,
            title="Agent: Evidence Sufficiency Check",
            description=f"Sufficiency evaluation: {'Sufficient' if sufficient else 'Insufficient — requesting secondary retrieval'}.",
            detail={"sufficient": sufficient, "top_rerank_score": top_score}
        ))
        return sufficient

    def _node_compress_context(self, state: AgentState) -> AgentState:
        compressed = self.compressor.compress_chunks(
            query=state["user_query"],
            chunks=state["reranked_chunks"]
        )
        state["compressed_context"] = compressed
        state["trace_steps"].append(RetrievalTraceStep(
            step_number=len(state["trace_steps"]) + 1,
            title="Agent: Contextual Compression",
            description=f"Compressed context to {len(compressed)} key evidence passages.",
            detail={"compressed_count": len(compressed)}
        ))
        return state

    def _node_generate_answer(self, state: AgentState) -> AgentState:
        ans, citations = self.llm_client.generate_answer(
            query=state["user_query"],
            context_chunks=state["compressed_context"],
            # Same grounding prompt as the other modes (openrouter_client.generate_answer).
            llm_provider=state.get("llm_provider"),
            llm_model=state.get("llm_model"),
            chat_history=state.get("chat_history"),
        )
        state["answer"] = ans
        state["citations"] = citations
        state["trace_steps"].append(RetrievalTraceStep(
            step_number=len(state["trace_steps"]) + 1,
            title="Agent: Agent Synthesis",
            description=f"Generated multi-evidence answer with {len(citations)} citations.",
            detail={"citations_count": len(citations)}
        ))
        return state

    def _node_verify_answer(self, state: AgentState) -> AgentState:
        ver = self.verifier.verify_answer(
            query=state["user_query"],
            answer=state["answer"],
            retrieved_chunks=state["compressed_context"],
            citations=state["citations"],
            requested_document_ids=state["document_ids"]
        )
        if not ver["grounded"] and "Contaminated" in ver["status"]:
            state["answer"] = EXACT_REFUSAL_MESSAGE
            state["citations"] = []
            state["compressed_context"] = []
            ver = {**ver, "status": "Insufficient Evidence"}

        # Safeguard: if answer indicates insufficient evidence, clear citations list
        ans_lower = state["answer"].lower()
        says_missing = any(p in ans_lower for p in (
            "could not find", "couldn't find enough information", "do not provide enough information",
            "do not contain enough relevant information", "insufficient evidence",
        ))
        cites_sources = re.search(r"\[\d+\]|【\d+", state["answer"]) is not None
        if says_missing and not cites_sources:  # partial answers keep their sources
            state["citations"] = []

        state["verification_status"] = ver["status"]
        if self.llm_client.last_used_provider == FALLBACK_PROVIDER and state["citations"]:
            state["verification_status"] = FALLBACK_STATUS
        state["trace_steps"].append(RetrievalTraceStep(
            step_number=len(state["trace_steps"]) + 1,
            title="Agent: Claim Verification",
            description=f"Verification result: {ver['status']}.",
            detail=ver
        ))
        return state
