import time
from collections import defaultdict
from typing import List, Dict, Tuple
from app.models.schemas import (
    RetrievalMode,
    ChatRequest,
    ChatResponse,
    DocumentChunk,
    RetrievalTraceStep
)
from app.llm import OpenRouterLLMClient
from app.retrieval.bm25_search import tokenize


class RLMContextExplorer:
    """
    Experimental RLM-style (active context exploration) mode.

    Instead of one similarity search, a deterministic controller explores the
    mounted document context with two tools:
      - search_context(term): exact-term scan over every chunk
      - slice_pages(doc, start, end): pull neighbouring pages of the best hit
    The explored slice then goes through the shared relevance gate, grounded
    generation and verification.

    NOTE: the controller is heuristic (keyword-driven); the LLM does not choose
    the tool calls itself.
    """
    def __init__(self):
        self.llm_client = OpenRouterLLMClient()
        self.max_tool_calls = 5

    def run_rlm_exploration(
        self,
        request: ChatRequest,
        all_doc_chunks: List[DocumentChunk]
    ) -> ChatResponse:
        from app.rag.grounded_answer import answer_from_candidates

        start_time = time.time()
        trace_steps: List[RetrievalTraceStep] = []

        def step(title: str, description: str, detail: dict) -> None:
            trace_steps.append(RetrievalTraceStep(
                step_number=len(trace_steps) + 1, title=title, description=description, detail=detail
            ))

        total_chars = sum(len(c.text) for c in all_doc_chunks)
        step(
            "RLM Sandbox: Mount Document Context",
            f"Mounted {len(all_doc_chunks)} chunks ({total_chars} chars) for exploration.",
            {"total_chunks": len(all_doc_chunks), "total_chars": total_chars},
        )

        # Tool: search_context ------------------------------------------------
        lowered = [(c, c.text.lower()) for c in all_doc_chunks]

        def tool_search_context(term: str) -> List[DocumentChunk]:
            return [c for c, low in lowered if term in low]

        # Tool: slice_pages (within one document) --------------------------
        def tool_slice_pages(document_id: str, start_p: int, end_p: int) -> List[DocumentChunk]:
            return [
                c for c in all_doc_chunks
                if c.document_id == document_id and start_p <= c.page_number <= end_p
            ]

        # Controller: search each distinct content term (rarest-looking first:
        # longer terms tend to be more specific), up to the tool budget.
        terms = sorted({t for t in tokenize(request.query) if len(t) > 2}, key=len, reverse=True)
        hit_counts: Dict[str, int] = defaultdict(int)
        by_id: Dict[str, DocumentChunk] = {}
        calls = 0
        for term in terms:
            if calls >= self.max_tool_calls - 1:  # keep one call for slice_pages
                break
            hits = tool_search_context(term)
            calls += 1
            for c in hits:
                hit_counts[c.chunk_id] += 1
                by_id[c.chunk_id] = c
            step(
                f"RLM Tool: search_context('{term}')",
                f"Exact-term scan returned {len(hits)} chunks.",
                {"action": "search_context", "term": term, "matched_count": len(hits)},
            )

        if not by_id:
            step("RLM Controller", "No query term occurs in the documents; nothing to explore.", {"terms": terms})
            return answer_from_candidates(
                request, [], self.llm_client, RetrievalMode.RLM_MODE, trace_steps, start_time
            )

        # Rank explored chunks by how many distinct query terms they contain
        ranked: List[Tuple[int, DocumentChunk]] = sorted(
            ((hit_counts[cid], c) for cid, c in by_id.items()),
            key=lambda x: x[0],
            reverse=True,
        )
        selected = [c for _, c in ranked[:4]]

        best = selected[0]
        sliced = tool_slice_pages(best.document_id, best.page_number, best.page_number + 1)
        step(
            f"RLM Tool: slice_pages('{best.document_name}', {best.page_number}, {best.page_number + 1})",
            f"Pulled {len(sliced)} neighbouring chunks around the strongest hit.",
            {"action": "slice_pages", "sliced_count": len(sliced)},
        )

        seen = set()
        explored: List[DocumentChunk] = []
        for c in selected + sliced:
            if c.chunk_id not in seen:
                seen.add(c.chunk_id)
                explored.append(c)

        return answer_from_candidates(
            request=request,
            candidates=explored,
            llm_client=self.llm_client,
            mode=RetrievalMode.RLM_MODE,
            trace_steps=trace_steps,
            start_time=start_time,
            system_instruction=(
                "You are IntelliDoc in context-exploration mode. The context below was gathered by "
                "searching the documents for the question's key terms.\n"
                "Answer using only that context. If it does not contain the answer, say: "
                '"I could not find this information in the provided dataset." Do not invent facts.\n'
                "Cite sources inline with bracketed numbers such as [1]."
            ),
        )
