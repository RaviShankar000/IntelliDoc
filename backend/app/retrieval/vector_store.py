import os
import math
from pathlib import Path
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings as ChromaSettings
from app.config import settings
from app.models.schemas import DocumentChunk

class LocalEmbedder:
    """
    Modular embedding helper. Uses SentenceTransformers if available, or a reliable
    tf-idf/hashing vector fallback to ensure local execution without requiring API keys.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._st_model = None
        try:
            from sentence_transformers import SentenceTransformer
            self._st_model = SentenceTransformer(model_name)
        except Exception as e:
            print(f"[VectorStore] SentenceTransformer init warning: {e}. Using deterministic feature encoder.")

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if self._st_model:
            embeddings = self._st_model.encode(texts, convert_to_numpy=True)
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
    def __init__(self):
        self.persist_dir = settings.CHROMA_PERSIST_DIR
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name="intellidoc_chunks",
            metadata={"hnsw:space": "cosine"}
        )
        self.embedder = LocalEmbedder(model_name=settings.EMBEDDING_MODEL)

    def add_chunks(self, chunks: List[DocumentChunk]):
        if not chunks:
            return
        
        ids = [c.chunk_id for c in chunks]
        texts = [c.text for c in chunks]
        metadatas = [
            {
                "document_id": c.document_id,
                "document_name": c.document_name,
                "page_number": c.page_number,
                "section_heading": c.section_heading or "",
                "char_count": c.char_count
            }
            for c in chunks
        ]
        
        embeddings = self.embedder.embed_texts(texts)
        
        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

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
            chunk = DocumentChunk(
                chunk_id=cid,
                document_id=meta["document_id"],
                document_name=meta["document_name"],
                page_number=int(meta["page_number"]),
                text=text,
                section_heading=meta.get("section_heading") or None,
                char_count=int(meta.get("char_count", len(text))),
                vector_rank=rank_idx + 1,
                vector_score=score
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

    def delete_document(self, document_id: str):
        try:
            self.collection.delete(where={"document_id": document_id})
        except Exception as e:
            print(f"[VectorStore] Delete warning for document {document_id}: {e}")

    def clear_all(self):
        try:
            self.client.delete_collection("intellidoc_chunks")
            self.collection = self.client.create_collection(
                name="intellidoc_chunks",
                metadata={"hnsw:space": "cosine"}
            )
        except Exception as e:
            print(f"[VectorStore] Clear collection error: {e}")
