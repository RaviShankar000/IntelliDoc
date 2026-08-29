import os
import re
import uuid
import datetime
import asyncio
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

    # Stream file to disk in chunks to avoid loading entire file in RAM
    file_size = 0
    try:
        with open(save_path, "wb") as out:
            while True:
                chunk = await file.read(65536)  # 64 KB chunks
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

    # Run the CPU-heavy ingestion pipeline in a thread pool so the event loop
    # stays unblocked and Railway's proxy timeout is never triggered.
    def _ingest() -> DocumentMetadata:
        import gc
        try:
            parsed = parse_pdf(save_path, max_pages=50)
            chunker = DocumentChunker(
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP
            )
            chunks = chunker.chunk_document(doc_id, parsed, ChunkingStrategy.FIXED_SIZE)

            clean_original_name = re.sub(r'^(doc_[0-9a-f]{8,}_)+', '', file.filename)
            now_dt = datetime.datetime.now(datetime.timezone.utc)

            meta = DocumentMetadata(
                id=doc_id,
                filename=save_path.name,
                original_name=clean_original_name,
                file_path=str(save_path),
                file_size_bytes=file_size,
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

            # Index in ChromaDB
            vector_store.add_chunks(chunks)

            # Re-index BM25 with all current chunks
            all_chunks = []
            for clist in CHUNK_REGISTRY.values():
                all_chunks.extend(clist)
            bm25_engine.index_chunks(all_chunks)

            gc.collect()
            return meta
        except ValueError as ve:
            if save_path.exists():
                os.remove(save_path)
            raise ve
        except Exception as e:
            if save_path.exists():
                os.remove(save_path)
            raise e

    try:
        meta = await asyncio.to_thread(_ingest)
        return meta
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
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
