import os
import re
import json
import uuid
import shutil
import datetime
import threading
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from fastapi import APIRouter, UploadFile, File, HTTPException, Header
from app.config import settings
from app.models.schemas import DocumentMetadata, DocumentChunk, ChunkingStrategy, DocumentHierarchy
from app.ingestion import parse_pdf, DocumentChunker, parse_dataset
from app.retrieval import VectorStore, BM25SearchEngine
from app.pageindex import StructureAwareRetriever
import logging
logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/documents", tags=["Documents"])

SUPPORTED_EXTENSIONS = {".pdf", ".csv", ".json"}
SAMPLE_DATASET_PATH = Path(__file__).resolve().parent.parent.parent.parent / "data" / "datasets" / "university_faq.csv"
SAMPLE_DOC_ID = "doc_sample_faq"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

# Session handling -----------------------------------------------------------
# Every browser sends a random X-Session-Id. Documents are only visible to the
# session that uploaded them (plus shared sample documents with session_id=None).
# Clients that send no header share the "public" session.
PUBLIC_SESSION = "public"
# Uploads restored from disk without an owner record are hidden from everyone
# and expire through the normal TTL cleanup.
UNOWNED_SESSION = "__unowned__"
_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def normalize_session_id(raw: Optional[str]) -> str:
    if raw and _SESSION_RE.match(raw.strip()):
        return raw.strip()
    return PUBLIC_SESSION


def session_header(x_session_id: Optional[str] = Header(default=None)) -> str:
    return normalize_session_id(x_session_id)


def is_visible(meta: DocumentMetadata, session_id: Optional[str]) -> bool:
    if meta.session_id is None:
        return True
    return meta.session_id == normalize_session_id(session_id)


# In-memory document & chunk registry ----------------------------------------
DOCUMENT_REGISTRY: Dict[str, DocumentMetadata] = {}
CHUNK_REGISTRY: Dict[str, List[DocumentChunk]] = {}
# Guards registry mutation + BM25 rebuilds (background indexing threads,
# cleanup worker and request handlers all touch them).
REGISTRY_LOCK = threading.RLock()

# Background indexing failures: doc_id -> (owner session, user-facing message).
# Bounded so a long-running server doesn't accumulate them forever.
INDEX_ERRORS: Dict[str, Tuple[str, str]] = {}
MAX_INDEX_ERRORS = 500
GENERIC_INDEX_ERROR = (
    "Could not read this file. Please check that it is a valid, non-empty PDF, CSV or JSON file."
)


def record_index_error(doc_id: str, session_id: str, error: Exception) -> str:
    # ValueErrors are raised deliberately by the parsers with user-facing text;
    # anything else is an internal error whose message would just confuse users.
    message = str(error) if isinstance(error, ValueError) else GENERIC_INDEX_ERROR
    with REGISTRY_LOCK:
        while len(INDEX_ERRORS) >= MAX_INDEX_ERRORS:
            INDEX_ERRORS.pop(next(iter(INDEX_ERRORS)))
        INDEX_ERRORS[doc_id] = (session_id, message)
    return message

vector_store = VectorStore()
bm25_engine = BM25SearchEngine()
structure_retriever = StructureAwareRetriever()


def get_registered_documents() -> List[DocumentMetadata]:
    return list(DOCUMENT_REGISTRY.values())


def visible_documents(session_id: Optional[str], indexed_only: bool = False) -> Dict[str, DocumentMetadata]:
    return {
        doc_id: meta
        for doc_id, meta in list(DOCUMENT_REGISTRY.items())
        if is_visible(meta, session_id) and (meta.indexed or not indexed_only)
    }


def _rebuild_bm25_index() -> int:
    with REGISTRY_LOCK:
        all_chunks: List[DocumentChunk] = []
        for clist in list(CHUNK_REGISTRY.values()):
            all_chunks.extend(clist)
        bm25_engine.index_chunks(all_chunks)
        return len(all_chunks)


# Sidecar metadata (ownership + timestamps survive restarts) -----------------
def _sidecar_path(doc_id: str) -> Path:
    return settings.UPLOAD_DIR / f".{doc_id}.meta"


def save_sidecar(meta: DocumentMetadata) -> None:
    data = {
        "session_id": meta.session_id,
        "original_name": meta.original_name,
        "uploaded_at": meta.uploaded_at,
        "last_used_at": meta.last_used_at,
        "sample_document": meta.sample_document,
    }
    try:
        tmp = _sidecar_path(meta.id).with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, _sidecar_path(meta.id))
    except Exception as e:
        logger.info(f"[Documents] Could not write metadata for {meta.id}: {e}")


def load_sidecar(doc_id: str) -> Optional[dict]:
    path = _sidecar_path(doc_id)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def delete_sidecar(doc_id: str) -> None:
    try:
        _sidecar_path(doc_id).unlink()
    except FileNotFoundError:
        pass
    except Exception as e:
        logger.info(f"[Documents] Could not delete metadata for {doc_id}: {e}")


def sanitize_filename(filename: str) -> str:
    """Strips any client-supplied directory parts and unsafe characters."""
    base = Path((filename or "").replace("\\", "/")).name
    suffix = Path(base).suffix.lower()
    stem = Path(base).stem
    stem = re.sub(r"[^A-Za-z0-9._ ()\-]+", "_", stem).strip(" ._") or "upload"
    return f"{stem[:120]}{suffix}"


# Ingestion ------------------------------------------------------------------
def ingest_file_sync(
    doc_id: str,
    file_path: Path,
    original_name: str,
    sample_document: bool = False,
    session_id: Optional[str] = None,
    uploaded_at: Optional[str] = None,
    last_used_at: Optional[str] = None,
    reuse_existing_vectors: bool = False,
    require_registered: bool = False,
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
        # Cite the user's file name, not the internal "doc_xxxxxxxx_" storage name
        for c in chunks:
            c.document_name = original_name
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

    # Chunk IDs are deterministic, so on restart the vectors already in Chroma
    # can be reused instead of re-embedding the whole upload directory.
    already_embedded = False
    if reuse_existing_vectors and chunks:
        try:
            got = vector_store.collection.get(where={"document_id": doc_id}, include=["metadatas"])
            existing = dict(zip(got.get("ids") or [], got.get("metadatas") or []))
        except Exception:
            existing = {}
        existing_ids = set(existing)
        already_embedded = existing_ids == {c.chunk_id for c in chunks} and all(
            (existing[c.chunk_id] or {}).get("document_name") == c.document_name for c in chunks
        )
        if existing_ids and not already_embedded:
            vector_store.delete_document(doc_id)
    if not already_embedded:
        vector_store.add_chunks(chunks)

    now_dt = datetime.datetime.now(datetime.timezone.utc)
    with REGISTRY_LOCK:
        existing = DOCUMENT_REGISTRY.get(doc_id)
        if require_registered and existing is None:
            # Deleted (by the user or TTL cleanup) while it was being indexed.
            vector_store.delete_document(doc_id)
            raise LookupError("Document was deleted while it was being indexed.")
        meta = DocumentMetadata(
            id=doc_id,
            filename=file_path.name,
            original_name=original_name,
            file_path=str(file_path),
            file_size_bytes=file_path.stat().st_size,
            total_pages=total_units,
            chunk_count=len(chunks),
            uploaded_at=uploaded_at or (existing.uploaded_at if existing else now_dt.isoformat()),
            last_used_at=last_used_at or (existing.last_used_at if existing else None),
            upload_timestamp=existing.upload_timestamp if existing else now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            indexed=True,
            chunking_strategy=ChunkingStrategy.FIXED_SIZE,
            sample_document=sample_document,
            file_type=file_type,
            cleaning_stats=cleaning_stats,
            session_id=session_id if session_id is not None else (existing.session_id if existing else None),
        )
        CHUNK_REGISTRY[doc_id] = chunks
        DOCUMENT_REGISTRY[doc_id] = meta
        _rebuild_bm25_index()
    save_sidecar(meta)
    return meta


_UPLOAD_NAME_RE = re.compile(rf"^({SAMPLE_DOC_ID}|doc_[0-9a-f]{{8}})_(.+)$")


def rehydrate_documents_from_disk():
    """
    Restores files in UPLOAD_DIR into the registry on startup, reusing their
    existing vectors, then prunes vectors that belong to no restored document.
    """
    if not settings.UPLOAD_DIR.exists():
        return
    for file_path in sorted(settings.UPLOAD_DIR.iterdir()):
        if (
            not file_path.is_file()
            or file_path.name.startswith(".")
            or file_path.suffix.lower() not in SUPPORTED_EXTENSIONS
        ):
            continue
        match = _UPLOAD_NAME_RE.match(file_path.name)
        if match:
            doc_id, original_name = match.group(1), match.group(2)
        else:
            doc_id = f"doc_{uuid.uuid4().hex[:8]}"
            original_name = file_path.name

        if doc_id in DOCUMENT_REGISTRY:
            continue

        sidecar = load_sidecar(doc_id) or {}
        is_sample = doc_id == SAMPLE_DOC_ID or bool(sidecar.get("sample_document"))
        if is_sample:
            session_id = None
        elif "session_id" in sidecar:
            session_id = sidecar["session_id"]
        else:
            session_id = UNOWNED_SESSION  # legacy upload with no owner record

        try:
            ingest_file_sync(
                doc_id,
                file_path,
                sidecar.get("original_name") or original_name,
                sample_document=is_sample,
                session_id=session_id,
                uploaded_at=sidecar.get("uploaded_at"),
                last_used_at=sidecar.get("last_used_at"),
                reuse_existing_vectors=True,
            )
        except Exception as e:
            logger.warning(f"[Rehydrate] Warning skipping {file_path}: {e}")

    total_chunks = _rebuild_bm25_index()
    pruned = vector_store.prune_documents_except(DOCUMENT_REGISTRY.keys())
    if pruned:
        logger.info(f"[Rehydrate] Pruned vectors of {len(pruned)} documents no longer on disk.")
    if total_chunks:
        logger.info(f"[Rehydrate] Restored {len(DOCUMENT_REGISTRY)} documents ({total_chunks} chunks).")


def load_sample_dataset(force: bool = False) -> DocumentMetadata:
    """Loads the bundled university_faq.csv dataset (shared with all sessions) if not already present."""
    existing = DOCUMENT_REGISTRY.get(SAMPLE_DOC_ID)
    if existing and not force:
        return existing

    if not SAMPLE_DATASET_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample dataset not found on disk.")

    dest_path = settings.UPLOAD_DIR / f"{SAMPLE_DOC_ID}_{SAMPLE_DATASET_PATH.name}"
    if not dest_path.exists():
        shutil.copy2(SAMPLE_DATASET_PATH, dest_path)

    return ingest_file_sync(
        doc_id=SAMPLE_DOC_ID,
        file_path=dest_path,
        original_name=SAMPLE_DATASET_PATH.name,
        sample_document=True,
        session_id=None,
        reuse_existing_vectors=True,
    )


def _get_visible_or_404(doc_id: str, session_id: str) -> DocumentMetadata:
    meta = DOCUMENT_REGISTRY.get(doc_id)
    if meta is None or not is_visible(meta, session_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return meta


# Routes ---------------------------------------------------------------------
@router.get("", response_model=List[DocumentMetadata])
def list_documents(x_session_id: Optional[str] = Header(default=None)):
    return list(visible_documents(x_session_id).values())


@router.post("/load-sample", response_model=DocumentMetadata)
def load_sample_dataset_endpoint():
    """Loads and indexes the bundled University FAQ CSV dataset."""
    return load_sample_dataset()


@router.post("/upload", response_model=DocumentMetadata)
async def upload_document(
    file: UploadFile = File(...),
    x_session_id: Optional[str] = Header(default=None),
):
    session_id = normalize_session_id(x_session_id)
    filename = sanitize_filename(file.filename or "uploaded_file")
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
                if file_size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=400, detail="File size exceeds 25MB limit.")
                out.write(chunk)
    except HTTPException:
        if save_path.exists():
            os.remove(save_path)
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
        session_id=session_id,
    )
    with REGISTRY_LOCK:
        DOCUMENT_REGISTRY[doc_id] = meta
    save_sidecar(meta)

    def _background_index():
        import gc
        try:
            updated = ingest_file_sync(
                doc_id, save_path, clean_original_name,
                session_id=session_id, uploaded_at=meta.uploaded_at,
                require_registered=True,
            )
            gc.collect()
            logger.info(f"[Upload] {clean_original_name}: indexed {updated.chunk_count} chunks.")
        except Exception as e:
            record_index_error(doc_id, session_id, e)
            with REGISTRY_LOCK:
                DOCUMENT_REGISTRY.pop(doc_id, None)
                CHUNK_REGISTRY.pop(doc_id, None)
            vector_store.delete_document(doc_id)
            delete_sidecar(doc_id)
            if save_path.exists():
                os.remove(save_path)
            kind = "rejected" if isinstance(e, ValueError) else "failed"
            logger.info(f"[Upload] {clean_original_name}: {kind} — {e}")

    t = threading.Thread(target=_background_index, daemon=True)
    t.start()

    return meta


@router.get("/status/{doc_id}")
def get_index_status(doc_id: str, x_session_id: Optional[str] = Header(default=None)):
    """Poll endpoint: returns the current indexing state for a document."""
    failure = INDEX_ERRORS.get(doc_id)
    if failure is not None and failure[0] == normalize_session_id(x_session_id):
        raise HTTPException(status_code=422, detail=failure[1])
    doc = _get_visible_or_404(doc_id, x_session_id)
    return {"id": doc_id, "indexed": doc.indexed, "chunk_count": doc.chunk_count}


@router.delete("/{doc_id}")
def delete_document(doc_id: str, x_session_id: Optional[str] = Header(default=None)):
    meta = _get_visible_or_404(doc_id, x_session_id)
    if meta.session_id is None:
        raise HTTPException(status_code=403, detail="The shared sample dataset cannot be deleted.")

    from app.services.cleanup_service import cleanup_manager
    doc_name = meta.original_name
    if not cleanup_manager.delete_document_by_id(doc_id):
        raise HTTPException(status_code=404, detail="Document not found.")

    return {"status": "success", "message": f"Document {doc_name} deleted."}


@router.get("/{doc_id}/chunks", response_model=List[DocumentChunk])
def get_document_chunks(doc_id: str, x_session_id: Optional[str] = Header(default=None)):
    _get_visible_or_404(doc_id, x_session_id)
    if doc_id not in CHUNK_REGISTRY:
        raise HTTPException(status_code=404, detail="Document chunks not found.")
    return CHUNK_REGISTRY[doc_id]


@router.get("/{doc_id}/hierarchy", response_model=DocumentHierarchy)
def get_document_hierarchy(doc_id: str, x_session_id: Optional[str] = Header(default=None)):
    meta = _get_visible_or_404(doc_id, x_session_id)
    if meta.file_type != "pdf":
        raise HTTPException(status_code=400, detail="Hierarchy tree is only supported for PDF documents.")
    parsed = parse_pdf(Path(meta.file_path))
    return structure_retriever.build_hierarchy(parsed, doc_id)
