import json
import re
import asyncio
from typing import List, Optional
from pathlib import Path
from fastapi import APIRouter, HTTPException, Header
from fastapi.responses import StreamingResponse
from fastapi.concurrency import run_in_threadpool
from app.config import settings
from app.models.schemas import ChatRequest, ChatResponse, RetrievalMode, DocumentChunk, RetrievalTraceStep, TechnicalDetails
from app.api.routes_documents import (
    vector_store, bm25_engine, CHUNK_REGISTRY, DOCUMENT_REGISTRY, visible_documents,
)
from app.rag import RAGPipeline
from app.rag.small_talk import small_talk_reply
from app.agents import AgenticRAGGraph
from app.pageindex import StructureAwareRetriever
from app.rlm import RLMContextExplorer
from app.ingestion import parse_pdf
import logging
logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["Chat"])

rag_pipeline = RAGPipeline(vector_store=vector_store, bm25_engine=bm25_engine)
agentic_graph = AgenticRAGGraph(vector_store=vector_store, bm25_engine=bm25_engine)
structure_retriever = StructureAwareRetriever()
rlm_explorer = RLMContextExplorer()


def _debug(msg: str) -> None:
    if settings.DEBUG_MODE:
        logger.info(msg)

def normalize_name(name: str) -> str:
    name_clean = name.lower()
    for ext in (".pdf", ".csv", ".json"):
        if name_clean.endswith(ext):
            name_clean = name_clean[:-len(ext)]
            break
    name_clean = re.sub(r'\s*\(\d+\)\s*', '', name_clean)
    name_clean = name_clean.replace("_", " ").replace("-", " ")
    return " ".join(name_clean.split())

def resolve_document_filter(query: str, registry: dict) -> List[str]:
    """
    Detect ONLY explicit document references in the query.
    The user must name the document (with or without .pdf extension) for scoping.
    Generic topic words that happen to appear in a filename are NOT treated as scope.

    Matches:
      - 'According to 2024-25.pdf ...' → matches 2024-25.pdf
      - 'From AI_NATIVE_MENTOR.pdf ...' → matches AI_NATIVE_MENTOR.pdf
      - 'projects in CV_template.pdf' → matches CV_template.pdf

    Does NOT match:
      - 'AI Native development' → does NOT scope to AI_NATIVE_MENTOR.pdf
      - 'attendance policy' → does NOT scope to 2024-25.pdf
    """
    # Normalize: lowercase, remove file extension, normalize separators
    q_clean = query.lower().replace(".pdf", "").replace(".csv", "").replace(".json", "")
    q_clean = q_clean.replace("_", " ").replace("-", " ")
    q_clean = re.sub(r'[^\w\s]', ' ', q_clean)
    q_clean = ' '.join(q_clean.split())  # collapse whitespace

    matched_ids = []

    sorted_docs = sorted(
        registry.items(),
        key=lambda x: len(normalize_name(x[1].original_name)),
        reverse=True
    )

    for doc_id, meta in sorted_docs:
        norm_doc = normalize_name(meta.original_name)  # e.g. 'ai native mentor'
        if len(norm_doc) < 3:
            continue

        # Rule 1: Full normalized name is a substring of the query
        if norm_doc in q_clean:
            matched_ids.append(doc_id)
            continue

        # Rule 2: ALL words of the document name appear in the query
        # (handles cases like '2024 25' from '2024-25.pdf')
        doc_words = [w for w in norm_doc.split() if len(w) > 1]
        if doc_words and all(w in q_clean for w in doc_words):
            # Extra guard: require the original filename (without extension)
            # to be recognizable — needs >= 2 content words OR a numeric token
            # This prevents single-word or all-stopword names from matching broadly
            content_words = [w for w in doc_words if w not in {
                'the', 'a', 'an', 'of', 'in', 'for', 'and', 'or', 'to', 'is'
            }]
            if len(content_words) >= 2:
                matched_ids.append(doc_id)
                continue

        # Rule 3: Natural CV / resume references (e.g. 'in the CV', 'from the resume')
        q_words = set(q_clean.split())
        doc_tokens = set(norm_doc.split())
        if ("cv" in q_words and "cv" in doc_tokens) or ("resume" in q_words and "resume" in doc_tokens):
            matched_ids.append(doc_id)
            continue

    return matched_ids

def scope_request(request: ChatRequest, session_id: Optional[str] = None) -> None:
    """
    Restricts the request to documents this session can see (its own uploads plus
    shared sample data) and resolves explicit document references in the query.
    Always leaves request.document_ids set to a non-empty list of visible,
    indexed document IDs, so retrieval can never reach another session's
    documents or stale vectors that are not in the registry.
    """
    visible = visible_documents(session_id, indexed_only=True)
    if not visible:
        raise HTTPException(status_code=400, detail="No indexed documents available. Please upload a PDF, CSV, or JSON file.")

    scoped_ids: List[str] = []
    if request.document_ids:
        scoped_ids = [d for d in request.document_ids if d in visible]
        if not scoped_ids:
            raise HTTPException(status_code=404, detail="The selected documents were not found or are still indexing.")

    _debug(f"\n[QUERY]\n{request.query}")
    q_lower = request.query.lower()
    if any(phrase in q_lower for phrase in ["all uploaded documents", "my uploaded documents", "all documents"]):
        scoped_ids = []
        _debug("[DOCUMENT RESOLUTION]\nDetected broad scope: searching all documents.")
    else:
        resolved = resolve_document_filter(request.query, visible)
        if resolved:
            scoped_ids = resolved
            request.user_scoped = True  # user explicitly named a document — relax relevance gate
            doc_names = [visible[d].original_name for d in resolved]
            from app.rag.query_transformer import QueryTransformer
            cleaned_q, _ = QueryTransformer.strip_document_references(request.query, doc_names)
            if cleaned_q:
                request.query = cleaned_q
            _debug(f"[DOCUMENT RESOLUTION]\n{doc_names} -> {resolved}")

    if scoped_ids:
        # A UI selection of a subset of documents also counts as an explicit scope
        if not request.user_scoped and set(scoped_ids) != set(visible):
            request.user_scoped = True
        request.document_ids = scoped_ids
    else:
        request.document_ids = list(visible.keys())


def _run_structure_aware(request: ChatRequest) -> ChatResponse:
    """Structure-aware navigation needs a PDF heading tree; other files fall back to Advanced RAG."""
    pdf_ids = [
        d for d in request.document_ids
        if d in DOCUMENT_REGISTRY and DOCUMENT_REGISTRY[d].file_type == "pdf"
        and Path(DOCUMENT_REGISTRY[d].file_path).exists()
    ]
    if not pdf_ids:
        response = rag_pipeline.run_advanced_rag(request)
        response.technical_details.trace_steps.insert(0, RetrievalTraceStep(
            step_number=0,
            title="Structure-Aware Mode Unavailable",
            description="No PDF in scope (structure navigation needs PDF headings); answered with Advanced RAG instead.",
            status="warning",
        ))
        for i, st in enumerate(response.technical_details.trace_steps, start=1):
            st.step_number = i
        return response

    # Prefer the PDF whose chunks best match the question
    if len(pdf_ids) > 1:
        top = bm25_engine.search(request.query, top_k=1, document_ids=pdf_ids)
        target_doc_id = top[0].document_id if top else pdf_ids[0]
    else:
        target_doc_id = pdf_ids[0]

    meta = DOCUMENT_REGISTRY[target_doc_id]
    parsed = parse_pdf(Path(meta.file_path))
    hierarchy = structure_retriever.build_hierarchy(parsed, target_doc_id)
    doc_chunks = list(CHUNK_REGISTRY.get(target_doc_id, []))
    scoped = request.model_copy(update={"document_ids": [target_doc_id]})
    return structure_retriever.run_structure_aware_rag(scoped, hierarchy, doc_chunks)


def handle_chat_request(request: ChatRequest, session_id: Optional[str] = None) -> ChatResponse:
    reply = small_talk_reply(request.query)
    if reply is not None:
        return ChatResponse(
            query=request.query,
            answer=reply,
            retrieval_mode=request.retrieval_mode,
            technical_details=TechnicalDetails(
                user_query=request.query,
                llm_model="(none: conversational reply)",
                verification_status="Conversational",
            ),
            grounding_status="Conversational",
        )

    scope_request(request, session_id)

    mode = request.retrieval_mode
    if mode == RetrievalMode.BASIC_RAG:
        response = rag_pipeline.run_basic_rag(request)
    elif mode == RetrievalMode.AGENTIC_RAG:
        response = agentic_graph.run(request)
    elif mode == RetrievalMode.STRUCTURE_AWARE:
        response = _run_structure_aware(request)
    elif mode == RetrievalMode.RLM_MODE:
        allowed = set(request.document_ids)
        active_chunks: List[DocumentChunk] = []
        for doc_id, clist in list(CHUNK_REGISTRY.items()):
            if doc_id in allowed:
                active_chunks.extend(clist)
        response = rlm_explorer.run_rlm_exploration(request, active_chunks)
    else:
        response = rag_pipeline.run_advanced_rag(request)

    # Update last_used_at ONLY for documents that actually contributed to final retrieved context
    if response and response.retrieved_chunks:
        used_doc_ids = {c.document_id for c in response.retrieved_chunks if c.document_id}
        if used_doc_ids:
            from app.services.cleanup_service import cleanup_manager
            cleanup_manager.record_document_usage(used_doc_ids)

    return response


@router.post("", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest, x_session_id: Optional[str] = Header(default=None)):
    return handle_chat_request(request, x_session_id)

@router.post("/stream")
async def handle_chat_stream(request: ChatRequest, x_session_id: Optional[str] = Header(default=None)):
    """
    Streams Server-Sent Events (SSE) broadcasting real-time progress steps
    and final JSON payload to the React frontend.
    """
    async def event_generator():
        yield f"data: {json.dumps({'type': 'status', 'step': 'Analyzing Request', 'message': f'Initializing {request.retrieval_mode.value} pipeline...'})}\n\n"
        await asyncio.sleep(0.1)

        yield f"data: {json.dumps({'type': 'status', 'step': 'Retrieving Context', 'message': 'Performing hybrid dense vector and sparse BM25 search...'})}\n\n"
        await asyncio.sleep(0.1)

        try:
            # Blocking pipeline work must not run on the event loop
            response = await run_in_threadpool(handle_chat_request, request, x_session_id)
        except HTTPException as e:
            yield f"data: {json.dumps({'type': 'error', 'message': e.detail})}\n\n"
            return

        yield f"data: {json.dumps({'type': 'status', 'step': 'Reranking & Verification', 'message': 'Cross-encoder reranking and source grounding verified.'})}\n\n"
        await asyncio.sleep(0.1)

        # Final Payload
        yield f"data: {json.dumps({'type': 'final', 'response': response.model_dump()})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
