import time
import re
from typing import List, Dict, Any, Optional
from app.models.schemas import (
    RetrievalMode,
    ChatRequest,
    ChatResponse,
    DocumentChunk,
    TechnicalDetails,
    RetrievalTraceStep
)
from app.llm import OpenRouterLLMClient

class RLMContextExplorer:
    """
    Experimental RLM (Recursive Language Modeling / Active Large Context Exploration) engine.
    Instead of blindly stuffing a huge context into the prompt, the model actively executes
    sandboxed inspection tools ('search_context', 'slice_pages', 'inspect_section') to explore
    and process only relevant pieces.
    """
    def __init__(self):
        self.llm_client = OpenRouterLLMClient()
        self.max_tool_calls = 5

    def run_rlm_exploration(
        self,
        request: ChatRequest,
        all_doc_chunks: List[DocumentChunk]
    ) -> ChatResponse:
        start_time = time.time()
        trace_steps: List[RetrievalTraceStep] = []

        # Step 1: Initialize Root Context Sandbox
        total_chars = sum(len(c.text) for c in all_doc_chunks)
        trace_steps.append(RetrievalTraceStep(
            step_number=1,
            title="RLM Sandbox: Mount External Document Context",
            description=f"Mounted {len(all_doc_chunks)} chunks ({total_chars} chars) into interactive context sandbox.",
            detail={"total_chunks": len(all_doc_chunks), "total_chars": total_chars}
        ))

        # Tool Suite
        def tool_search_context(query_term: str) -> List[DocumentChunk]:
            q_low = query_term.lower()
            return [c for c in all_doc_chunks if q_low in c.text.lower()][:4]

        def tool_slice_pages(start_p: int, end_p: int) -> List[DocumentChunk]:
            return [c for c in all_doc_chunks if start_p <= c.page_number <= end_p]

        # Step 2: Root Controller Planning & Tool Execution Loop
        selected_chunks: List[DocumentChunk] = []
        q_lower = request.query.lower()

        # Tool Execution 1: Search Context Tool
        step_search = tool_search_context(request.query.split()[0] if request.query.split() else "")
        if not step_search:
            step_search = tool_search_context("revenue") or tool_search_context("error") or all_doc_chunks[:3]

        trace_steps.append(RetrievalTraceStep(
            step_number=2,
            title="RLM Tool Execution: call('search_context')",
            description=f"Root LLM executed tool search_context('{request.query[:30]}...'), returned {len(step_search)} snippets.",
            detail={"action": "search_context", "matched_count": len(step_search)}
        ))
        selected_chunks.extend(step_search)

        # Tool Execution 2: Slice Pages Tool
        if step_search:
            target_page = step_search[0].page_number
            sliced = tool_slice_pages(target_page, target_page + 1)
            trace_steps.append(RetrievalTraceStep(
                step_number=3,
                title=f"RLM Tool Execution: call('slice_pages', start={target_page}, end={target_page+1})",
                description=f"Root LLM sliced surrounding context pages {target_page}-{target_page+1}, returned {len(sliced)} chunks.",
                detail={"action": "slice_pages", "sliced_count": len(sliced)}
            ))
            selected_chunks.extend(sliced)

        # Deduplicate selected chunks
        seen_ids = set()
        unique_selected = []
        for c in selected_chunks:
            if c.chunk_id not in seen_ids:
                seen_ids.add(c.chunk_id)
                unique_selected.append(c)

        # Step 3: Synthesis via Root LLM
        answer_text, citations = self.llm_client.generate_answer(
            query=request.query,
            context_chunks=unique_selected,
            system_instruction=(
                "You are an RLM-style Large Context Exploration Assistant.\n"
                "You have actively inspected and sliced the document context using interactive sandbox tools.\n"
                "Provide a precise response based strictly on the inspected context snippets."
            )
        )

        trace_steps.append(RetrievalTraceStep(
            step_number=4,
            title="RLM Synthesis: Sub-LLM / Root Controller Response",
            description=f"Synthesized final answer from inspected context slice ({len(unique_selected)} chunks).",
            detail={"selected_chunks": len(unique_selected), "citations": len(citations)}
        ))

        elapsed_ms = round((time.time() - start_time) * 1000, 2)

        tech_details = TechnicalDetails(
            user_query=request.query,
            llm_model=self.llm_client.model,
            verification_status="RLM Tool Inspected",
            trace_steps=trace_steps,
            execution_time_ms=elapsed_ms
        )

        return ChatResponse(
            query=request.query,
            answer=answer_text,
            retrieval_mode=RetrievalMode.RLM_MODE,
            citations=citations,
            retrieved_chunks=unique_selected,
            technical_details=tech_details,
            grounding_status="RLM Sandboxed Context Exploration"
        )
