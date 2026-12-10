from fastapi import APIRouter
from app.models.schemas import (
    ChatRequest,
    RetrievalMode,
    StrategyComparisonResponse,
    StrategyResult
)
from app.api.routes_chat import rag_pipeline, agentic_graph

router = APIRouter(prefix="/api/retrieval", tags=["Retrieval Comparison"])

@router.post("/compare", response_model=StrategyComparisonResponse)
def compare_retrieval_strategies(request: ChatRequest):
    """
    Executes the user's query across Basic RAG, Advanced RAG, and Agentic RAG
    simultaneously, collecting empirical performance metrics (latency, chunk count, citations).
    """
    query = request.query

    # 1. Run Basic RAG
    req_basic = ChatRequest(
        query=query,
        retrieval_mode=RetrievalMode.BASIC_RAG,
        document_ids=request.document_ids,
        llm_provider=request.llm_provider,
        llm_model=request.llm_model,
    )
    res_basic = rag_pipeline.run_basic_rag(req_basic)

    # 2. Run Advanced RAG
    req_adv = ChatRequest(
        query=query,
        retrieval_mode=RetrievalMode.ADVANCED_RAG,
        document_ids=request.document_ids,
        llm_provider=request.llm_provider,
        llm_model=request.llm_model,
    )
    res_adv = rag_pipeline.run_advanced_rag(req_adv)

    # 3. Run Agentic RAG
    req_agent = ChatRequest(
        query=query,
        retrieval_mode=RetrievalMode.AGENTIC_RAG,
        document_ids=request.document_ids,
        llm_provider=request.llm_provider,
        llm_model=request.llm_model,
    )
    res_agent = agentic_graph.run(req_agent)

    results = [
        StrategyResult(
            mode=RetrievalMode.BASIC_RAG,
            mode_label="Basic Vector RAG",
            answer=res_basic.answer,
            citations=res_basic.citations,
            retrieved_chunk_count=len(res_basic.retrieved_chunks),
            latency_ms=res_basic.technical_details.execution_time_ms,
            grounding_status=res_basic.grounding_status,
            technical_details=res_basic.technical_details
        ),
        StrategyResult(
            mode=RetrievalMode.ADVANCED_RAG,
            mode_label="Advanced RAG (Hybrid + Rerank + Compress)",
            answer=res_adv.answer,
            citations=res_adv.citations,
            retrieved_chunk_count=len(res_adv.retrieved_chunks),
            latency_ms=res_adv.technical_details.execution_time_ms,
            grounding_status=res_adv.grounding_status,
            technical_details=res_adv.technical_details
        ),
        StrategyResult(
            mode=RetrievalMode.AGENTIC_RAG,
            mode_label="Agentic RAG (LangGraph Multi-Step)",
            answer=res_agent.answer,
            citations=res_agent.citations,
            retrieved_chunk_count=len(res_agent.retrieved_chunks),
            latency_ms=res_agent.technical_details.execution_time_ms,
            grounding_status=res_agent.grounding_status,
            technical_details=res_agent.technical_details
        )
    ]

    return StrategyComparisonResponse(query=query, results=results)
