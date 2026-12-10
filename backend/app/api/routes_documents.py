import os
import re
import uuid
import shutil
import datetime
import threading
from pathlib import Path
from typing import List, Dict
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.config import settings
from app.models.schemas import DocumentMetadata, DocumentChunk, ChunkingStrategy, DocumentHierarchy
from app.ingestion import parse_pdf, DocumentChunker, parse_dataset
from app.retrieval import VectorStore, BM25SearchEngine
from app.pageindex import StructureAwareRetriever

router = APIRouter(prefix="/api/documents", tags=["Documents"])

SUPPORTED_EXTENSIONS = {".pdf", ".csv", ".json"}
SAMPLE_DATASET_PATH = Path(__file__).resolve().parent.parent.parent.parent / "data" / "datasets" / "university_faq.csv"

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


def _rebuild_bm25_index():
    all_chunks: List[DocumentChunk] = []
    for clist in CHUNK_REGISTRY.values():
        all_chunks.extend(clist)
    bm25_engine.index_chunks(all_chunks)
    return len(all_chunks)


def ingest_file_sync(
    doc_id: str,
    file_path: Path,
    original_name: str,
    sample_document: bool = False,
) -> DocumentMetadata:
    """Parses, cleans, chunks, and indexes a PDF, CSV, or JSON file synchronously."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        parsed = parse_pdf(file_path, max_pages=50)
        chunker = DocumentChunker(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
        chunks = chunker.chunk_document(doc_id, parsed, ChunkingStrategy.FIXED_SIZE)
        total_units = parsed.total_pages
        file_type = "pdf"
        cleaning_stats = None
    elif suffix in {".csv", ".json"}:
        chunks, cleaning_stats, _ = parse_dataset(
            document_id=doc_id,
            file_path=file_path,
            display_name=original_name,
        )
        total_units = cleaning_stats["clean_rows"]
        file_type = suffix.lstrip(".")
    else:
        raise ValueError(f"Unsupported file type '{suffix}'. Allowed: .pdf, .csv, .json")

    CHUNK_REGISTRY[doc_id] = chunks
    vector_store.add_chunks(chunks)
    _rebuild_bm25_index()

    now_dt = datetime.datetime.now(datetime.timezone.utc)
    existing = DOCUMENT_REGISTRY.get(doc_id)
    meta = DocumentMetadata(
        id=doc_id,
        filename=file_path.name,
        original_name=original_name,
        file_path=str(file_path),
        file_size_bytes=file_path.stat().st_size,
        total_pages=total_units,
        chunk_count=len(chunks),
        uploaded_at=existing.uploaded_at if existing else now_dt.isoformat(),
        last_used_at=existing.last_used_at if existing else None,
        upload_timestamp=existing.upload_timestamp if existing else now_dt.strftime("%Y-%m-%d %H:%M:%S"),
        indexed=True,
        chunking_strategy=ChunkingStrategy.FIXED_SIZE,
        sample_document=sample_document,
        file_type=file_type,
        cleaning_stats=cleaning_stats,
    )
    DOCUMENT_REGISTRY[doc_id] = meta
    return meta


def rehydrate_documents_from_disk():
    """Scans UPLOAD_DIR on startup and restores any existing PDF/CSV/JSON files into the registry and search indexes."""
    if not settings.UPLOAD_DIR.exists():
        return
    for file_path in sorted(settings.UPLOAD_DIR.iterdir()):
        if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        doc_filename = file_path.name
        match = re.match(r"^(doc_[0-9a-f]{8,})_(.+)$", doc_filename)
        if match:
            doc_id = match.group(1)
            original_name = match.group(2)
        else:
            doc_id = f"doc_{uuid.uuid4().hex[:8]}"
            original_name = doc_filename

        if doc_id in DOCUMENT_REGISTRY:
            continue

        try:
            ingest_file_sync(doc_id, file_path, original_name)
        except Exception as e:
            print(f"[Rehydrate] Warning skipping {file_path}: {e}")

    total_chunks = _rebuild_bm25_index()
    if total_chunks:
        print(f"[Rehydrate] Restored {len(DOCUMENT_REGISTRY)} documents ({total_chunks} chunks).")


def load_sample_dataset(force: bool = False) -> DocumentMetadata:
    """Loads the bundled university_faq.csv dataset if not already present."""
    for meta in DOCUMENT_REGISTRY.values():
        if meta.original_name == SAMPLE_DATASET_PATH.name and not force:
            return meta

    if not SAMPLE_DATASET_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample dataset not found on disk.")

    doc_id = "doc_sample_faq"
    dest_path = settings.UPLOAD_DIR / f"{doc_id}_{SAMPLE_DATASET_PATH.name}"
    if not dest_path.exists():
        shutil.copy2(SAMPLE_DATASET_PATH, dest_path)

    return ingest_file_sync(
        doc_id=doc_id,
        file_path=dest_path,
        original_name=SAMPLE_DATASET_PATH.name,
        sample_document=True,
    )


@router.get("", response_model=List[DocumentMetadata])
def list_documents():
    return list(DOCUMENT_REGISTRY.values())


@router.post("/load-sample", response_model=DocumentMetadata)
def load_sample_dataset_endpoint():
    """Loads and indexes the bundled University FAQ CSV dataset."""
    return load_sample_dataset()


@router.post("/upload", response_model=DocumentMetadata)
async def upload_document(file: UploadFile = File(...)):
    filename = file.filename or "uploaded_file"
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, CSV, and JSON files are supported.",
        )

    doc_id = f"doc_{uuid.uuid4().hex[:8]}"
    save_path = settings.UPLOAD_DIR / f"{doc_id}_{filename}"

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

    clean_original_name = re.sub(r"^(doc_[0-9a-f]{8,}_)+", "", filename)
    now_dt = datetime.datetime.now(datetime.timezone.utc)

    # Register immediately with indexed=False so the client gets a fast 200 response
    meta = DocumentMetadata(
        id=doc_id,
        filename=save_path.name,
        original_name=clean_original_name,
        file_path=str(save_path),
        file_size_bytes=file_size,
        total_pages=0,
        chunk_count=0,
        uploaded_at=now_dt.isoformat(),
        last_used_at=None,
        upload_timestamp=now_dt.strftime("%Y-%m-%d %H:%M:%S"),
        indexed=False,
        chunking_strategy=ChunkingStrategy.FIXED_SIZE,
        sample_document=False,
        file_type=suffix.lstrip("."),
    )
    DOCUMENT_REGISTRY[doc_id] = meta

    def _background_index():
        import gc
        try:
            updated = ingest_file_sync(doc_id, save_path, clean_original_name)
            gc.collect()
            print(f"[Upload] {clean_original_name}: indexed {updated.chunk_count} chunks.")
        except ValueError as ve:
            INDEX_ERRORS[doc_id] = str(ve)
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
    if meta.file_type != "pdf":
        raise HTTPException(status_code=400, detail="Hierarchy tree is only supported for PDF documents.")
    parsed = parse_pdf(Path(meta.file_path))
    return structure_retriever.build_hierarchy(parsed, doc_id)
