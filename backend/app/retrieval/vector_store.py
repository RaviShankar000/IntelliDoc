import os
import json
import math
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings as ChromaSettings
from app.config import settings
from app.models.schemas import DocumentChunk
import logging
logger = logging.getLogger(__name__)

# Serialise all indexing operations so concurrent uploads don't double RAM usage
_INDEX_LOCK = threading.Lock()

class LocalEmbedder:
    """
    Modular embedding helper. Uses SentenceTransformers if available, or a reliable
    tf-idf/hashing vector fallback to ensure local execution without requiring API keys.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._st_model = None
        self._onnx_model = None
        from app.retrieval.onnx_models import use_onnx_backend
        if use_onnx_backend():
            try:
                from app.retrieval.onnx_models import OnnxSentenceEmbedder
                self._onnx_model = OnnxSentenceEmbedder(model_name)
                self._onnx_model.encode(["warmup text"])
                logger.info(f"[VectorStore] Embeddings: {model_name} via ONNX Runtime (no PyTorch).")
                return
            except Exception as e:
                logger.warning(f"[VectorStore] ONNX embedder init warning: {e}. Trying sentence-transformers.")
        try:
            import torch
            from sentence_transformers import SentenceTransformer
            # Pin to CPU — hosted containers have no GPU, so skip CUDA detection overhead
            torch.set_num_threads(2)
            self._st_model = SentenceTransformer(model_name, device="cpu")
            # Warm up model so first user upload avoids cold-start latency
            with torch.no_grad():
                self._st_model.encode(["warmup text"], show_progress_bar=False, convert_to_numpy=True)
        except Exception as e:
            logger.warning(f"[VectorStore] SentenceTransformer init warning: {e}. Using deterministic feature encoder.")

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        if not texts:
            return []
        if self._onnx_model:
            return self._onnx_model.encode(texts, batch_size=batch_size).tolist()
        if self._st_model:
            import torch
            with torch.no_grad():
                embeddings = self._st_model.encode(
                    texts,
                    batch_size=batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True
                )
            return embeddings.tolist()
        
        # Fallback deterministic bag-of-words / hash embedding generator (dim=384)
        dim = 384
        result = []
        for t in texts:
            words = t.lower().split()
            vec = [0.0] * dim
            for w in words:
                h = abs(hash(w)) % dim
                vec[h] += 1.0
            norm = math.sqrt(sum(x*x for x in vec)) or 1.0
            vec = [x / norm for x in vec]
            result.append(vec)
        return result

    def embed_query(self, query: str) -> List[float]:
        return self.embed_texts([query])[0]

class VectorStore:
    """ChromaDB collection + embedder.

    By default it opens the persistent collection used by the API. The Streamlit
    app passes its own `client`, a per-session `collection_name` and one shared
    `embedder`, so every browser session gets a private index while the model is
    loaded only once.
    """

    DEFAULT_COLLECTION = "intellidoc_chunks"

    def __init__(self, client=None, collection_name: str = "intellidoc_chunks", embedder: "LocalEmbedder" = None):
        self.collection_name = collection_name
        if client is None:
            self.persist_dir = settings.CHROMA_PERSIST_DIR
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.client = client
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        self.embedder = embedder or LocalEmbedder(model_name=settings.EMBEDDING_MODEL)

    def drop(self):
        """Delete this store's collection (used when a Streamlit session expires)."""
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass

    def add_chunks(self, chunks: List[DocumentChunk]):
        """Batch-embed and upsert chunks into ChromaDB. Thread-safe via module-level lock."""
        if not chunks:
            return
        
        import gc
        # Use very small batches to stay within Railway's 512MB RAM limit:
        # - embed_batch=16: ~10MB peak tensor RAM per call
        # - upsert_batch=50: small ChromaDB write transactions
        embed_batch = 16
        upsert_batch = 50

        with _INDEX_LOCK:
            for i in range(0, len(chunks), upsert_batch):
                batch_chunks = chunks[i:i + upsert_batch]
                batch_ids = [c.chunk_id for c in batch_chunks]
                batch_texts = [c.text for c in batch_chunks]
                batch_metadatas = [
                    {
                        "document_id": c.document_id,
                        "document_name": c.document_name,
                        "page_number": c.page_number,
                        "section_heading": c.section_heading or "",
                        "char_count": c.char_count,
                        "row_data_json": json.dumps(c.row_data) if c.row_data else ""
                    }
                    for c in batch_chunks
                ]

                batch_embeddings = self.embedder.embed_texts(batch_texts, batch_size=embed_batch)
                self.collection.upsert(
                    ids=batch_ids,
                    documents=batch_texts,
                    embeddings=batch_embeddings,
                    metadatas=batch_metadatas
                )
                del batch_texts, batch_embeddings, batch_metadatas, batch_chunks
                gc.collect()

    def search(self, query: str, top_k: int = 20, document_ids: Optional[List[str]] = None) -> List[DocumentChunk]:
        if self.collection.count() == 0:
            return []

        query_vector = self.embedder.embed_query(query)
        where_clause = None
        if document_ids:
            if len(document_ids) == 1:
                where_clause = {"document_id": document_ids[0]}
            else:
                where_clause = {"document_id": {"$in": document_ids}}

        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k, self.collection.count()),
            where=where_clause
        )

        matched_chunks: List[DocumentChunk] = []
        if not results or not results["ids"] or not results["ids"][0]:
            return matched_chunks

        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results.get("distances", [[0.0] * len(ids)])[0]

        for rank_idx, (cid, text, meta, dist) in enumerate(zip(ids, documents, metadatas, distances)):
            # Convert cosine distance to cosine similarity score
            score = round(1.0 - float(dist), 4)
            row_data = None
            raw_row_json = meta.get("row_data_json")
            if raw_row_json:
                try:
                    row_data = json.loads(raw_row_json)
                except Exception:
                    row_data = None
            chunk = DocumentChunk(
                chunk_id=cid,
                document_id=meta["document_id"],
                document_name=meta["document_name"],
                page_number=int(meta["page_number"]),
                text=text,
                section_heading=meta.get("section_heading") or None,
                char_count=int(meta.get("char_count", len(text))),
                vector_rank=rank_idx + 1,
                vector_score=score,
                row_data=row_data
            )
            matched_chunks.append(chunk)

        return matched_chunks

    def get_document_chunks(self, document_id: str) -> List[str]:
        """Returns list of chunk IDs associated with a specific document_id."""
        try:
            res = self.collection.get(where={"document_id": document_id})
            return res.get("ids", [])
        except Exception:
            return []

    def prune_documents_except(self, keep_document_ids) -> List[str]:
        """
        Deletes vectors whose document_id is not in `keep_document_ids`.
        Run at startup so vectors left behind by deleted/expired documents (or by
        earlier test runs) can never be retrieved again.
        """
        keep = set(keep_document_ids)
        try:
            metas = self.collection.get(include=["metadatas"]).get("metadatas") or []
        except Exception as e:
            logger.warning(f"[VectorStore] Prune scan failed: {e}")
            return []
        stale = sorted({m.get("document_id") for m in metas if m and m.get("document_id") not in keep})
        if stale:
            with _INDEX_LOCK:
                try:
                    self.collection.delete(where={"document_id": {"$in": stale}})
                except Exception as e:
                    logger.warning(f"[VectorStore] Prune delete failed: {e}")
                    return []
        return stale

    def delete_document(self, document_id: str):
        try:
            self.collection.delete(where={"document_id": document_id})
        except Exception as e:
            logger.warning(f"[VectorStore] Delete warning for document {document_id}: {e}")

    def clear_all(self):
        try:
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
        except Exception as e:
            logger.warning(f"[VectorStore] Clear collection error: {e}")
