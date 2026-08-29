import os
import re
import uuid
import datetime
import asyncio
import threading
from pathlib import Path
from typing import List, Dict, Any
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.config import settings
from app.models.schemas import DocumentMetadata, DocumentChunk, ChunkingStrategy, DocumentHierarchy
from app.ingestion import parse_pdf, DocumentChunker
from app.retrieval import VectorStore, BM25SearchEngine
from app.pageindex import StructureAwareRetriever

router = APIRouter(prefix="/api/documents", tags=["Documents"])

# In-memory document & chunk registry
DOCUMENT_REGISTRY: Dict[str, DocumentMetadata] = {}
CHUNK_REGISTRY: Dict[str, List[DocumentChunk]] = {}

# Error log for background indexing failures
INDEX_ERRORS: Dict[str, str] = {}

vector_store = VectorStore()
bm25_engine = BM25SearchEngine()
structure_retriever = StructureAwareRetriever()

def get_registered_documents() -> List[DocumentMetadata]:
    return list(DOCUMENT_REGISTRY.values())

def rehydrate_documents_from_disk():
    """Scans UPLOAD_DIR on startup and restores any existing PDFs into the registry and search indexes."""
    if not settings.UPLOAD_DIR.exists():
        return
    for pdf_path in settings.UPLOAD_DIR.glob("*.pdf"):
        doc_filename = pdf_path.name
        match = re.match(r'^(doc_[0-9a-f]{8,})_(.+)$', doc_filename)
        if match:
            doc_id = match.group(1)
            original_name = match.group(2)
        else:
            doc_id = f"doc_{uuid.uuid4().hex[:8]}"
            original_name = doc_filename

        if doc_id in DOCUMENT_REGISTRY:
            continue

        try:
            parsed = parse_pdf(pdf_path, max_pages=50)
            chunker = DocumentChunker(chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP)
            chunks = chunker.chunk_document(doc_id, parsed, ChunkingStrategy.FIXED_SIZE)

            now_dt = datetime.datetime.now(datetime.timezone.utc)
            meta = DocumentMetadata(
                id=doc_id,
                filename=doc_filename,
                original_name=original_name,
                file_path=str(pdf_path),
                file_size_bytes=pdf_path.stat().st_size,
                total_pages=parsed.total_pages,
                chunk_count=len(chunks),
                uploaded_at=now_dt.isoformat(),
                last_used_at=None,
                upload_timestamp=now_dt.strftime("%Y-%m-%d %H:%M:%S"),
                indexed=True,
                chunking_strategy=ChunkingStrategy.FIXED_SIZE,
                sample_document=False
            )
            DOCUMENT_REGISTRY[doc_id] = meta
            CHUNK_REGISTRY[doc_id] = chunks
            vector_store.add_chunks(chunks)
        except Exception as e:
            print(f"[Rehydrate] Warning skipping {pdf_path}: {e}")

    all_chunks = []
    for clist in CHUNK_REGISTRY.values():
        all_chunks.extend(clist)
    if all_chunks:
        bm25_engine.index_chunks(all_chunks)
        print(f"[Rehydrate] Restored {len(DOCUMENT_REGISTRY)} documents ({len(all_chunks)} chunks).")

@router.get("", response_model=List[DocumentMetadata])
def list_documents():
    return list(DOCUMENT_REGISTRY.values())

@router.post("/upload", response_model=DocumentMetadata)
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF documents are supported.")

    doc_id = f"doc_{uuid.uuid4().hex[:8]}"
    save_path = settings.UPLOAD_DIR / f"{doc_id}_{file.filename}"

    # Stream file to disk in 64KB chunks to avoid loading entire file in RAM
    file_size = 0
    try:
        with open(save_path, "wb") as out:
            while True:
                chunk = await file.read(65536)
                if not chunk:
                    break
                file_size += len(chunk)
                if file_size > 25 * 1024 * 1024:  # 25 MB limit
                    out.close()
                    if save_path.exists():
                        os.remove(save_path)
                    raise HTTPException(status_code=400, detail="File size exceeds 25MB limit.")
                out.write(chunk)
    except HTTPException:
        raise
    except Exception as e:
        if save_path.exists():
            os.remove(save_path)
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {str(e)}")

    clean_original_name = re.sub(r'^(doc_[0-9a-f]{8,}_)+', '', file.filename)
    now_dt = datetime.datetime.now(datetime.timezone.utc)

    # Register the document immediately with indexed=False so the client
    # gets a fast 200 response and can poll for completion.
    meta = DocumentMetadata(
        id=doc_id,
        filename=save_path.name,
        original_name=clean_original_name,
        file_path=str(save_path),
        file_size_bytes=file_size,
        total_pages=0,         # filled in after parsing
        chunk_count=0,         # filled in after chunking
        uploaded_at=now_dt.isoformat(),
        last_used_at=None,
        upload_timestamp=now_dt.strftime("%Y-%m-%d %H:%M:%S"),
        indexed=False,         # will flip to True once background job finishes
        chunking_strategy=ChunkingStrategy.FIXED_SIZE,
        sample_document=False
    )
    DOCUMENT_REGISTRY[doc_id] = meta

    # Kick off heavy ingestion in a daemon background thread so we return
    # the 200 immediately and never hit Railway's 30-second proxy timeout.
    def _background_index():
        import gc
        try:
            parsed = parse_pdf(save_path, max_pages=50)
            chunker = DocumentChunker(
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP
            )
            chunks = chunker.chunk_document(doc_id, parsed, ChunkingStrategy.FIXED_SIZE)

            CHUNK_REGISTRY[doc_id] = chunks

            # Index in ChromaDB (batched, memory-safe)
            vector_store.add_chunks(chunks)

            # Re-index BM25 with all current chunks
            all_chunks = []
            for clist in CHUNK_REGISTRY.values():
                all_chunks.extend(clist)
            bm25_engine.index_chunks(all_chunks)

            # Update metadata with accurate counts and mark as ready
            updated = DOCUMENT_REGISTRY.get(doc_id)
            if updated:
                updated.total_pages = parsed.total_pages
                updated.chunk_count = len(chunks)
                updated.indexed = True
                DOCUMENT_REGISTRY[doc_id] = updated

            gc.collect()
            print(f"[Upload] {clean_original_name}: indexed {len(chunks)} chunks from {parsed.total_pages} pages.")
        except ValueError as ve:
            INDEX_ERRORS[doc_id] = str(ve)
            # Remove stub so it doesn't appear as an empty document
            DOCUMENT_REGISTRY.pop(doc_id, None)
            if save_path.exists():
                os.remove(save_path)
            print(f"[Upload] {clean_original_name}: rejected — {ve}")
        except Exception as e:
            INDEX_ERRORS[doc_id] = str(e)
            DOCUMENT_REGISTRY.pop(doc_id, None)
            if save_path.exists():
                os.remove(save_path)
            print(f"[Upload] {clean_original_name}: failed — {e}")

    t = threading.Thread(target=_background_index, daemon=True)
    t.start()

    return meta


@router.get("/status/{doc_id}")
def get_index_status(doc_id: str):
    """Poll endpoint: returns the current indexing state for a document."""
    if doc_id in INDEX_ERRORS:
        raise HTTPException(status_code=422, detail=INDEX_ERRORS[doc_id])
    if doc_id not in DOCUMENT_REGISTRY:
        raise HTTPException(status_code=404, detail="Document not found.")
    doc = DOCUMENT_REGISTRY[doc_id]
    return {"id": doc_id, "indexed": doc.indexed, "chunk_count": doc.chunk_count}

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
