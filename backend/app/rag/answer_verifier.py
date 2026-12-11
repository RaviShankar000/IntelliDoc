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

        # 1) Citations must point at sources that were actually given to the LLM.
        cited_ids = {int(n) for n in re.findall(r"[\[【]\s*(\d+)", answer or "")}
        valid_ids = {c.citation_id for c in citations} if citations else set(range(1, len(retrieved_chunks) + 1))
        invalid = sorted(cited_ids - valid_ids)
        if invalid:
            return {
                "status": "Rejected (Invalid Citation)",
                "grounded": False,
                "score": 0.0,
                "unsupported_elements": [f"[{n}]" for n in invalid],
                "reason": f"Answer cites source(s) {invalid} that were not retrieved.",
            }
        # 2) A factual answer has to cite at least one source.
        if not cited_ids:
            return {
                "status": "Rejected (No Citation)",
                "grounded": False,
                "score": 0.0,
                "reason": "Answer does not cite any retrieved source.",
            }

        # 3) Every number in the answer should appear in the cited evidence (or the question).
        #    Numbers are compared whole: "$6,200" -> "6200", "75 %" -> "75%".
        corpus_text = " ".join([c.text or c.compressed_text or "" for c in retrieved_chunks])
        answer_body = re.sub(r"[\[【][^\]】]*[\]】]", " ", answer or "")  # drop citation markers
        answer_body = re.sub(r"\b(?:Page|Row)\s+\d+\b", " ", answer_body, flags=re.IGNORECASE)
        numbers_in_answer = _numbers(answer_body)
        numbers_in_corpus = _numbers(f"{corpus_text} {query or ''}")
        unsupported_numbers = sorted(numbers_in_answer - numbers_in_corpus)

        if unsupported_numbers:
            return {
                "status": "Partially Supported (Numeric Discrepancy)",
                "grounded": True,
                "score": 0.75,
                "unsupported_elements": unsupported_numbers,
                "reason": f"Answer contains numbers {unsupported_numbers} that are not in the retrieved evidence "
                          "(for example a calculated total).",
            }

        return {
            "status": "Fully Supported",
            "grounded": True,
            "score": 1.0,
            "unsupported_elements": [],
            "reason": "Citations point at retrieved sources and every number appears in them.",
        }


_NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def _numbers(text: str) -> set:
    """Whole numbers in text, normalised: '6,200' -> '6200', '75 %' -> '75%', '3.40' -> '3.4'."""
    out = set()
    for m in _NUMBER_RE.finditer(text or ""):
        raw = m.group(0).replace(",", "")
        if "." in raw:
            raw = raw.rstrip("0").rstrip(".")
        tail = text[m.end():m.end() + 2].lstrip()
        out.add(raw + ("%" if tail.startswith("%") else ""))
        out.add(raw)
    return out
