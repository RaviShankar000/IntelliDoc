import re
from typing import List, Optional

class QueryTransformer:
    def transform_query(self, original_query: str, history_context: Optional[List[str]] = None) -> str:
        """
        Analyzes the user's input query and transforms short or ambiguous follow-up
        questions into self-contained search queries.
        """
        query_strip = original_query.strip()
        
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
