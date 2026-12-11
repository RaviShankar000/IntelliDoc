import os
import asyncio
import datetime
from pathlib import Path
from typing import Optional, List, Iterable, Dict, Set
from app.config import settings
from app.models.schemas import DocumentMetadata
import logging
logger = logging.getLogger(__name__)

def parse_iso_datetime(dt_str: Optional[str]) -> Optional[datetime.datetime]:
    """Parses an ISO format datetime string into a UTC-aware datetime object."""
    if not dt_str:
        return None
    try:
        clean_str = dt_str.replace("Z", "+00:00")
        dt = datetime.datetime.fromisoformat(clean_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt
    except Exception:
        try:
            dt = datetime.datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S")
            return dt.replace(tzinfo=datetime.timezone.utc)
        except Exception:
            return None

class DocumentCleanupManager:
    """
    Manages document inactivity lifecycles and background TTL cleanup.
    
    TTL Policy:
    - If last_used_at is NULL: expires after DOCUMENT_TTL_SECONDS from uploaded_at.
    - If last_used_at is not NULL: expires after DOCUMENT_TTL_SECONDS from last_used_at.
    """
    def __init__(self):
        self._worker_task: Optional[asyncio.Task] = None
        self._is_running = False

    def record_document_usage(
        self,
        document_ids: Iterable[str],
        timestamp: Optional[datetime.datetime] = None
    ) -> List[str]:
        """
        Updates last_used_at timestamp for all documents that contributed
        to the final retrieved context set.
        """
        from app.api.routes_documents import DOCUMENT_REGISTRY, save_sidecar
        
        now_dt = timestamp or datetime.datetime.now(datetime.timezone.utc)
        now_iso = now_dt.isoformat()
        updated_docs = []

        for doc_id in document_ids:
            meta = DOCUMENT_REGISTRY.get(doc_id)
            if meta is not None:
                meta.last_used_at = now_iso
                save_sidecar(meta)  # keep TTL across restarts
                updated_docs.append(doc_id)
                if settings.DEBUG_MODE:
                    logger.info(f"[DocumentUsage] Updated last_used_at for document_id={doc_id} to {now_iso}")

        return updated_docs

    def is_document_expired(
        self,
        meta: DocumentMetadata,
        now: Optional[datetime.datetime] = None,
        ttl_seconds: Optional[int] = None
    ) -> bool:
        """
        Evaluates whether a given document has expired based on its last_used_at or uploaded_at.
        """
        if meta.sample_document:
            return False  # shared sample dataset is available to every session

        current_time = now or datetime.datetime.now(datetime.timezone.utc)
        ttl = ttl_seconds if ttl_seconds is not None else settings.DOCUMENT_TTL_SECONDS

        if meta.last_used_at:
            ref_time = parse_iso_datetime(meta.last_used_at)
        else:
            ref_time = parse_iso_datetime(meta.uploaded_at) or parse_iso_datetime(meta.upload_timestamp)

        if not ref_time:
            return False

        elapsed_seconds = (current_time - ref_time).total_seconds()
        return elapsed_seconds >= ttl

    def delete_document_by_id(self, doc_id: str) -> bool:
        """
        Safely removes a document from the registry, ChromaDB vector store,
        physical file storage, and search indexes.
        """
        from app.api.routes_documents import (
            DOCUMENT_REGISTRY,
            CHUNK_REGISTRY,
            REGISTRY_LOCK,
            vector_store,
            delete_sidecar,
            _rebuild_bm25_index,
        )

        with REGISTRY_LOCK:
            meta = DOCUMENT_REGISTRY.pop(doc_id, None)
            if not meta:
                return False
            CHUNK_REGISTRY.pop(doc_id, None)

            # 1. Re-index remaining active chunks in BM25
            try:
                _rebuild_bm25_index()
            except Exception as e:
                logger.warning(f"[DocumentCleanup] Warning reindexing BM25: {e}")

        # 2. Remove associated ChromaDB vector chunks
        try:
            vector_store.delete_document(doc_id)
        except Exception as e:
            logger.warning(f"[DocumentCleanup] Warning deleting vector chunks for {doc_id}: {e}")

        # 3. Remove physical uploaded file and its metadata record
        if meta.file_path and Path(meta.file_path).exists():
            try:
                os.remove(meta.file_path)
            except Exception as e:
                logger.warning(f"[DocumentCleanup] Warning deleting file {meta.file_path}: {e}")
        delete_sidecar(doc_id)

        logger.info(f"[DocumentCleanup] Removed: document_id={doc_id}")
        return True

    def check_and_cleanup_expired(
        self,
        now: Optional[datetime.datetime] = None,
        ttl_seconds: Optional[int] = None
    ) -> List[str]:
        """
        Scans all registered documents, identifies expired items, and safely deletes them.
        """
        from app.api.routes_documents import DOCUMENT_REGISTRY

        current_time = now or datetime.datetime.now(datetime.timezone.utc)
        ttl = ttl_seconds if ttl_seconds is not None else settings.DOCUMENT_TTL_SECONDS

        if settings.DEBUG_MODE:
            logger.info(f"[DocumentCleanup] Checking expired documents (active_count={len(DOCUMENT_REGISTRY)}, ttl={ttl}s)")

        expired_ids: List[str] = []
        for doc_id, meta in list(DOCUMENT_REGISTRY.items()):
            if self.is_document_expired(meta, now=current_time, ttl_seconds=ttl):
                expired_ids.append(doc_id)

        deleted_ids: List[str] = []
        for doc_id in expired_ids:
            # Re-check concurrency guard: check latest status in registry before deletion
            meta = DOCUMENT_REGISTRY.get(doc_id)
            if meta and self.is_document_expired(meta, now=current_time, ttl_seconds=ttl):
                logger.info(f"[DocumentCleanup] Expired: document_id={doc_id}, filename={meta.original_name}")
                if self.delete_document_by_id(doc_id):
                    deleted_ids.append(doc_id)

        return deleted_ids

    async def _worker_loop(self):
        """Background asynchronous cleanup loop."""
        logger.info(f"[DocumentCleanup] Cleanup worker started (interval={settings.DOCUMENT_CLEANUP_INTERVAL_SECONDS}s, ttl={settings.DOCUMENT_TTL_SECONDS}s)")
        while self._is_running:
            try:
                await asyncio.sleep(settings.DOCUMENT_CLEANUP_INTERVAL_SECONDS)
                if not self._is_running:
                    break
                # Deletion does blocking Chroma/file I/O: keep it off the event loop.
                await asyncio.to_thread(self.check_and_cleanup_expired)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning(f"[DocumentCleanup] Worker cycle exception: {e}")

    def start_worker(self):
        """Starts the periodic background cleanup worker task."""
        if self._worker_task is None or self._worker_task.done():
            self._is_running = True
            try:
                loop = asyncio.get_running_loop()
                self._worker_task = loop.create_task(self._worker_loop())
            except RuntimeError:
                pass

    def stop_worker(self):
        """Stops the periodic background cleanup worker task."""
        self._is_running = False
        if self._worker_task and not self._worker_task.done():
            self._worker_task.cancel()
            self._worker_task = None
        logger.info("[DocumentCleanup] Cleanup worker stopped.")

cleanup_manager = DocumentCleanupManager()
