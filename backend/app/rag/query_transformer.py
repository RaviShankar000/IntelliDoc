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

    _FOLLOW_UP_REFERENCES = {
        "it", "its", "it's", "that", "this", "they", "them", "those", "these",
        "he", "she", "his", "her", "same", "above", "previous", "former", "latter",
    }
    _FOLLOW_UP_OPENERS = ("what about", "how about", "and ", "also ", "what else", "tell me more", "more ")

    @classmethod
    def is_follow_up(cls, query: str) -> bool:
        """True when a query can't stand on its own and needs the previous turn."""
        q = query.lower().strip()
        words = re.findall(r"[a-z0-9']+", q)
        if len(words) <= 2:
            return True
        if q.startswith(cls._FOLLOW_UP_OPENERS):
            return True
        return any(w in cls._FOLLOW_UP_REFERENCES for w in words)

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

        # Only genuine follow-ups ("what about its fees?", "and on Sunday?", "fees?")
        # borrow content words from the most recent user turns. A short but
        # self-contained question ("When is the add/drop deadline?") must not, or
        # the previous topic leaks into retrieval and pulls in unrelated rows.
        if history_context and self.is_follow_up(query_strip):
            stop = {"about", "which", "there", "their", "these", "those", "would", "could", "should", "what", "where"}
            current = {w.lower() for w in re.findall(r"[a-zA-Z0-9]+", query_strip)}
            unique_kw: List[str] = []
            for turn in reversed(history_context[-2:]):
                for k in re.findall(r"[a-zA-Z0-9]+", turn):
                    kl = k.lower()
                    if len(kl) > 4 and kl not in stop and kl not in current and kl not in unique_kw:
                        unique_kw.append(kl)
            unique_kw = unique_kw[:3]
            if unique_kw:
                return f"{query_strip} ({' '.join(unique_kw)})"

        return query_strip
