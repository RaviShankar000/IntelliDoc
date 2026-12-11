import re
from typing import List
from app.models.schemas import DocumentChunk

class ContextCompressor:
    def __init__(self, min_sentence_overlap: int = 1):
        self.min_sentence_overlap = min_sentence_overlap

    def compress_chunks(self, query: str, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        """
        Compresses retrieved text chunks by keeping only relevant sentences
        that contain query keywords or key numeric/technical facts.
        """
        query_terms = set(re.findall(r'[a-zA-Z0-9]+', query.lower()))
        compressed_list: List[DocumentChunk] = []

        for chunk in chunks:
            if chunk.row_data:
                # A dataset row is already short, and dropping a sentence can drop the
                # qualifier the answer depends on ("Full-time Ph.D. students receive...").
                compressed_list.append(chunk.model_copy(update={"compressed_text": chunk.text}))
                continue
            # Split at a full stop only when the next sentence starts with a capital,
            # so abbreviations such as "Ph.D. students" or "M.S. thesis" stay whole.
            sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z"\'(\[])', chunk.text)
            relevant_sentences = []

            for sent in sentences:
                sent_terms = set(re.findall(r'[a-zA-Z0-9]+', sent.lower()))
                # Check for word overlap or numbers/codes in sentence
                common_terms = query_terms.intersection(sent_terms)
                has_numbers = bool(re.search(r'\d+', sent)) and any(q_term in sent.lower() for q_term in query_terms if len(q_term) > 2)

                if len(common_terms) >= self.min_sentence_overlap or has_numbers or len(sentences) <= 2:
                    relevant_sentences.append(sent.strip())

            compressed_text = " ".join(relevant_sentences) if relevant_sentences else chunk.text
            
            # Clone chunk with compressed_text
            compressed_chunk = DocumentChunk(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                document_name=chunk.document_name,
                page_number=chunk.page_number,
                text=chunk.text,
                section_heading=chunk.section_heading,
                char_count=chunk.char_count,
                vector_rank=chunk.vector_rank,
                vector_score=chunk.vector_score,
                bm25_rank=chunk.bm25_rank,
                bm25_score=chunk.bm25_score,
                rrf_score=chunk.rrf_score,
                rerank_score=chunk.rerank_score,
                compressed_text=compressed_text,
                row_data=chunk.row_data
            )
            compressed_list.append(compressed_chunk)

        return compressed_list
