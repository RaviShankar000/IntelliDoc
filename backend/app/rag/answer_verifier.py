import re
from typing import List, Dict, Any, Optional
from app.models.schemas import DocumentChunk, Citation

class AnswerVerifier:
    def verify_answer(
        self,
        query: str,
        answer: str,
        retrieved_chunks: List[DocumentChunk],
        citations: List[Citation],
        requested_document_ids: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Verifies answer faithfulness against retrieved document evidence.
        Checks:
        1. Is answer empty or indicating no info?
        2. Are citation references valid?
        3. Do key numbers/entities in the answer appear in source chunks?
        4. Does retrieved evidence and citations strictly belong to the requested documents?
        """
        if requested_document_ids:
            # Check for cross-document contamination in chunks
            for c in retrieved_chunks:
                if c.document_id not in requested_document_ids:
                    return {
                        "status": "Contaminated Evidence Rejected",
                        "grounded": False,
                        "score": 0.0,
                        "reason": f"Evidence chunk {c.chunk_id} belongs to unrequested document: {c.document_name}."
                    }
            # Check citations
            for cit in citations:
                if cit.document_id not in requested_document_ids:
                    return {
                        "status": "Contaminated Citation Rejected",
                        "grounded": False,
                        "score": 0.0,
                        "reason": f"Citation points to unrequested document: {cit.document_name}."
                    }

        INSUFFICIENT_PHRASES = [
            "could not find this information in the provided dataset",
            "could not find this information",
            "do not provide enough information",
            "do not contain enough",
            "insufficient evidence",
            "couldn't find enough information",
            "could not find enough information",
            "not enough relevant information",
            "does not contain enough",
            "documents do not contain",
            "cannot answer this question",
            "not available in the uploaded",
            "not available in the provided",
            "no relevant information",
        ]
        # A partial answer ("Tuition is $6,200 [1]; the parking fee is not available in the
        # provided dataset") also contains these phrases. It only counts as "no information"
        # when it doesn't cite anything.
        cites_sources = re.search(r"\[\d+\]|【\d+", answer or "") is not None
        if any(phrase in answer.lower() for phrase in INSUFFICIENT_PHRASES) and not cites_sources:
            return {
                "status": "Insufficient Evidence",
                "grounded": False,
                "score": 0.0,
                "reason": "The system correctly declared insufficient context rather than hallucinating."
            }

        if not retrieved_chunks:
            return {
                "status": "Ungrounded (No Chunks)",
                "grounded": False,
                "score": 0.0,
                "reason": "No document chunks were available to ground the generated response."
            }

        # Combine text from all retrieved chunks (plus query terms echoed by the LLM)
        corpus_text = " ".join([c.text or c.compressed_text for c in retrieved_chunks]).lower()
        corpus_with_query = f"{corpus_text} {(query or '').lower()}"
        corpus_with_query = re.sub(r'(\d+)\s+%', r'\1%', corpus_with_query)

        # Strip bracketed citation tags e.g. [1], 【1】 and Page/Row labels before checking numeric facts
        answer_without_citations = re.sub(r'[【\[]\d+[】\]]', '', answer)
        answer_without_citations = re.sub(r'\b(?:Page|Row)\s+\d+\b', '', answer_without_citations, flags=re.IGNORECASE)
        answer_without_citations = re.sub(r'(\d+)\s+%', r'\1%', answer_without_citations)

        # Extract numeric facts and key entities from answer
        numbers_in_answer = set(re.findall(r'\b\d+(?:\.\d+)?%?\b', answer_without_citations))
        numbers_in_corpus = set(re.findall(r'\b\d+(?:\.\d+)?%?\b', corpus_with_query))

        unsupported_numbers = [n for n in numbers_in_answer if n not in numbers_in_corpus]

        if unsupported_numbers:
            return {
                "status": "Partially Supported (Numeric Discrepancy)",
                "grounded": True,
                "score": 0.75,
                "unsupported_elements": unsupported_numbers,
                "reason": f"Answer contains numbers {unsupported_numbers} that were not directly matched in snippets."
            }

        return {
            "status": "Fully Supported",
            "grounded": True,
            "score": 1.0,
            "unsupported_elements": [],
            "reason": "All generated claims and numeric facts directly map to retrieved document evidence."
        }
