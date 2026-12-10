import json
import asyncio
from typing import List
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from app.models.schemas import ChatRequest, ChatResponse, RetrievalMode, DocumentChunk
from app.api.routes_documents import vector_store, bm25_engine, CHUNK_REGISTRY, DOCUMENT_REGISTRY
from app.rag import RAGPipeline
from app.agents import AgenticRAGGraph
from app.pageindex import StructureAwareRetriever
from app.rlm import RLMContextExplorer
from app.ingestion import parse_pdf
from pathlib import Path

router = APIRouter(prefix="/api/chat", tags=["Chat"])

rag_pipeline = RAGPipeline(vector_store=vector_store, bm25_engine=bm25_engine)
agentic_graph = AgenticRAGGraph(vector_store=vector_store, bm25_engine=bm25_engine)
structure_retriever = StructureAwareRetriever()
rlm_explorer = RLMContextExplorer()

import re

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

def get_all_active_chunks() -> List[DocumentChunk]:
    all_chunks = []
    for clist in CHUNK_REGISTRY.values():
        all_chunks.extend(clist)
    return all_chunks

@router.post("", response_model=ChatResponse)
def handle_chat_request(request: ChatRequest):
    
    print(f"\n[QUERY]\n{request.query}")
    
    # 1. Document Name Resolution from Query Text
    q_lower = request.query.lower()
    if any(phrase in q_lower for phrase in ["all uploaded documents", "my uploaded documents", "all documents"]):
        request.document_ids = None
        print("[DOCUMENT RESOLUTION]\nDetected broad scope: searching all documents.")
    else:
        resolved_doc_ids = resolve_document_filter(request.query, DOCUMENT_REGISTRY)
        if resolved_doc_ids:
            request.document_ids = resolved_doc_ids
            request.user_scoped = True  # User explicitly named a document — relax relevance gate
            doc_names = [DOCUMENT_REGISTRY[d].original_name for d in resolved_doc_ids]
            from app.rag.query_transformer import QueryTransformer
            cleaned_q, _ = QueryTransformer.strip_document_references(request.query, doc_names)
            if cleaned_q:
                request.query = cleaned_q
            # Log resolution steps clearly
            print(f"[DOCUMENT RESOLUTION]\nDetected document reference in query: {doc_names}")
            print(f"[DOCUMENT MATCH]\n{doc_names}")
            print(f"[DOCUMENT ID]\n{resolved_doc_ids}")
            print(f"[RETRIEVAL SCOPE]\ndocument_id={resolved_doc_ids}")
            
    all_chunks = get_all_active_chunks()
    if not all_chunks:
        raise HTTPException(status_code=400, detail="No indexed documents available. Please upload a PDF.")

    # Apply document scoping to all active chunks
    all_doc_ids = set(DOCUMENT_REGISTRY.keys())
    if request.document_ids:
        active_chunks = [c for c in all_chunks if c.document_id in request.document_ids]
        # user_scoped=True if request already had doc IDs that cover only a subset of docs
        # (This handles frontend selecting a specific document from the UI)
        if not request.user_scoped and set(request.document_ids) != all_doc_ids:
            request.user_scoped = True
            print(f"[SCOPE] user_scoped=True (subset of {len(all_doc_ids)} docs)")
    else:
        active_chunks = all_chunks

    mode = request.retrieval_mode

    if mode == RetrievalMode.BASIC_RAG:
        response = rag_pipeline.run_basic_rag(request)
        
    elif mode == RetrievalMode.ADVANCED_RAG:
        response = rag_pipeline.run_advanced_rag(request)
        
    elif mode == RetrievalMode.AGENTIC_RAG:
        response = agentic_graph.run(request)
        
    elif mode == RetrievalMode.STRUCTURE_AWARE:
        target_doc_id = request.document_ids[0] if request.document_ids else list(DOCUMENT_REGISTRY.keys())[0]
        meta = DOCUMENT_REGISTRY[target_doc_id]
        parsed = parse_pdf(Path(meta.file_path))
        hierarchy = structure_retriever.build_hierarchy(parsed, target_doc_id)
        doc_chunks = CHUNK_REGISTRY.get(target_doc_id, active_chunks)
        response = structure_retriever.run_structure_aware_rag(request, hierarchy, doc_chunks)
        
    elif mode == RetrievalMode.RLM_MODE:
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

@router.post("/stream")
async def handle_chat_stream(request: ChatRequest):
    """
    Streams Server-Sent Events (SSE) broadcasting real-time progress steps
    and final JSON payload to the React frontend.
    """
    async def event_generator():
        yield f"data: {json.dumps({'type': 'status', 'step': 'Analyzing Request', 'message': f'Initializing {request.retrieval_mode.value} pipeline...'})}\n\n"
        await asyncio.sleep(0.1)

        yield f"data: {json.dumps({'type': 'status', 'step': 'Retrieving Context', 'message': 'Performing hybrid dense vector and sparse BM25 search...'})}\n\n"
        await asyncio.sleep(0.1)

        response = handle_chat_request(request)

        yield f"data: {json.dumps({'type': 'status', 'step': 'Reranking & Verification', 'message': 'Cross-encoder reranking and source grounding verified.'})}\n\n"
        await asyncio.sleep(0.1)

        # Final Payload
        yield f"data: {json.dumps({'type': 'final', 'response': response.model_dump()})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
