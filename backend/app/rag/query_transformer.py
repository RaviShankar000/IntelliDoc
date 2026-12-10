import re
from typing import List, Optional, Tuple


class QueryTransformer:
    @staticmethod
    def strip_document_references(
        query: str,
        document_names: Optional[List[str]] = None,
    ) -> Tuple[str, bool]:
        """
        Detects explicit document/dataset filename references in `query`
        (e.g. 'projects mentioned in the k ravi shankar patro pdf') and strips
        the filename phrase so retrieval matches the actual topic rather than
        header/contact text containing the filename words.
        """
        if not query or not document_names:
            return query, False

        cleaned = query.strip()
        matched = False

        sorted_names = sorted(set(document_names), key=len, reverse=True)
        for raw_name in sorted_names:
            stem = re.sub(r"\.(pdf|csv|json)$", "", raw_name, flags=re.IGNORECASE)
            stem = re.sub(r"\s*\(\d+\)\s*", " ", stem)
            tokens = [t for t in re.split(r"[\s_\-]+", stem.strip()) if t]
            if not tokens:
                continue

            escaped_tokens = [re.escape(t) for t in tokens]
            name_pat = r"[\s_\-]+".join(escaped_tokens)
            full_pat = (
                r"\b(?:according\s+to|based\s+on|in|from|of|inside|within|on)?\s*"
                r"(?:the\s+)?"
                + name_pat
                + r"(?:\s*\.?\s*(?:pdf|csv|json))?\b"
            )

            if re.search(full_pat, cleaned, flags=re.IGNORECASE):
                matched = True
                candidate = re.sub(full_pat, " ", cleaned, flags=re.IGNORECASE)
                candidate = re.sub(r"\s+", " ", candidate).strip(" ,.?!;:-")
                if candidate and len(candidate) >= 3:
                    cleaned = candidate

        return cleaned, matched

    def transform_query(
        self,
        original_query: str,
        history_context: Optional[List[str]] = None,
        document_names: Optional[List[str]] = None,
    ) -> str:
        """
        Analyzes the user's input query, strips explicit document filename noise,
        and transforms short or ambiguous follow-up questions into self-contained search queries.
        """
        query_strip, _ = self.strip_document_references(original_query, document_names)
        
        # Don't alter long specific queries
        if len(query_strip.split()) > 7:
            return query_strip

        # Handle common short follow-up patterns
        q_lower = query_strip.lower()
        if q_lower in ["what was the fix?", "how to fix it?", "what is the solution?"]:
            return "What resolution or fix is recommended for reported system errors and code diagnostic failures?"
        
        if q_lower in ["what was revenue?", "what is the revenue?", "show revenue"]:
            return "What was the company's total annual and quarterly revenue financial breakdown for 2025 and 2024?"
            
        if q_lower in ["what are the risks?", "risk factors", "risks"]:
            return "What are the main regulatory compliance and data security risk factors reported by the company?"

        # If context history exists, append key context keywords
        if history_context:
            recent_terms = " ".join(history_context[-2:])
            keywords = re.findall(r'[a-zA-Z0-9]+', recent_terms)
            unique_kw = list(set([k for k in keywords if len(k) > 4]))[:3]
            if unique_kw:
                return f"{query_strip} ({' '.join(unique_kw)})"

        return query_strip
