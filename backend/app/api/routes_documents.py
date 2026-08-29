import os
import re
import uuid
import datetime
from pathlib import Path
from typing import List, Dict, Any
from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from app.config import settings
from app.models.schemas import DocumentMetadata, DocumentChunk, ChunkingStrategy, DocumentHierarchy
from app.ingestion import parse_pdf, DocumentChunker
from app.retrieval import VectorStore, BM25SearchEngine
from app.pageindex import StructureAwareRetriever

router = APIRouter(prefix="/api/documents", tags=["Documents"])

# In-memory document & chunk registry
DOCUMENT_REGISTRY: Dict[str, DocumentMetadata] = {}
CHUNK_REGISTRY: Dict[str, List[DocumentChunk]] = {}

vector_store = VectorStore()
bm25_engine = BM25SearchEngine()
structure_retriever = StructureAwareRetriever()

def get_registered_documents() -> List[DocumentMetadata]:
    return list(DOCUMENT_REGISTRY.values())

@router.get("", response_model=List[DocumentMetadata])
def list_documents():
    return list(DOCUMENT_REGISTRY.values())

@router.post("/upload", response_model=DocumentMetadata)
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF documents are supported.")

    doc_id = f"doc_{uuid.uuid4().hex[:8]}"
    save_path = settings.UPLOAD_DIR / f"{doc_id}_{file.filename}"

    # Save uploaded file
    content = await file.read()
    if len(content) > 25 * 1024 * 1024:  # 25MB limit
        raise HTTPException(status_code=400, detail="File size exceeds 25MB limit.")

    with open(save_path, "wb") as f:
        f.write(content)

    # Ingestion Pipeline
    try:
        parsed = parse_pdf(save_path, max_pages=50)
        chunker = DocumentChunker(chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP)
        chunks = chunker.chunk_document(doc_id, parsed, ChunkingStrategy.FIXED_SIZE)

        # Strip any internal doc_xxxxxxxx_ prefix from original_name for clean display
        clean_original_name = re.sub(r'^(doc_[0-9a-f]{8,}_)+', '', file.filename)
        now_utc = datetime.timezone.utc
        now_dt = datetime.datetime.now(now_utc)
        now_iso = now_dt.isoformat()

        meta = DocumentMetadata(
            id=doc_id,
            filename=save_path.name,
            original_name=clean_original_name,
            file_path=str(save_path),
            file_size_bytes=len(content),
            total_pages=parsed.total_pages,
            chunk_count=len(chunks),
            uploaded_at=now_iso,
            last_used_at=None,
            upload_timestamp=now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            indexed=True,
            chunking_strategy=ChunkingStrategy.FIXED_SIZE,
            sample_document=False
        )

        DOCUMENT_REGISTRY[doc_id] = meta
        CHUNK_REGISTRY[doc_id] = chunks

        # Index in ChromaDB & BM25
        vector_store.add_chunks(chunks)
        all_chunks = []
        for clist in CHUNK_REGISTRY.values():
            all_chunks.extend(clist)
        bm25_engine.index_chunks(all_chunks)

        import gc
        gc.collect()

        return meta
    except ValueError as ve:
        if save_path.exists():
            os.remove(save_path)
        raise HTTPException(status_code=400, detail=str(ve))
    except HTTPException:
        raise
    except Exception as e:
        if save_path.exists():
            os.remove(save_path)
        raise HTTPException(status_code=500, detail=f"Failed to process PDF ingestion: {str(e)}")

@router.delete("/{doc_id}")
def delete_document(doc_id: str):
    if doc_id not in DOCUMENT_REGISTRY:
        raise HTTPException(status_code=404, detail="Document not found.")

    from app.services.cleanup_service import cleanup_manager
    doc_name = DOCUMENT_REGISTRY[doc_id].original_name
    success = cleanup_manager.delete_document_by_id(doc_id)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found.")

    return {"status": "success", "message": f"Document {doc_name} deleted."}

@router.get("/{doc_id}/chunks", response_model=List[DocumentChunk])
def get_document_chunks(doc_id: str):
    if doc_id not in CHUNK_REGISTRY:
        raise HTTPException(status_code=404, detail="Document chunks not found.")
    return CHUNK_REGISTRY[doc_id]

@router.get("/{doc_id}/hierarchy", response_model=DocumentHierarchy)
def get_document_hierarchy(doc_id: str):
    if doc_id not in DOCUMENT_REGISTRY:
        raise HTTPException(status_code=404, detail="Document not found.")

    meta = DOCUMENT_REGISTRY[doc_id]
    parsed = parse_pdf(Path(meta.file_path))
    return structure_retriever.build_hierarchy(parsed, doc_id)
