import time
from typing import List, Optional
from app.models.schemas import (
    RetrievalMode,
    ChatRequest,
    ChatResponse,
    DocumentChunk,
    DocumentHierarchy,
    StructureNode,
    TechnicalDetails,
    RetrievalTraceStep
)
from app.ingestion.pdf_parser import ParsedDocument
from app.llm import OpenRouterLLMClient

class StructureAwareRetriever:
    def __init__(self):
        self.llm_client = OpenRouterLLMClient()

    def build_hierarchy(self, parsed_doc: ParsedDocument, document_id: str) -> DocumentHierarchy:
        """
        Extracts document hierarchy (Headings, Sections, Subsections, Page Ranges)
        from PDF layout metadata to build a PageIndex-style document structure tree.
        """
        nodes: List[StructureNode] = []
        
        for page in parsed_doc.pages:
            for h_idx, heading in enumerate(page.headings):
                level = 1 if ("SECTION" in heading.upper() or heading.startswith("1.") or heading.startswith("2.")) else 2
                node_id = f"node_{document_id}_p{page.page_number}_{h_idx}"
                
                node = StructureNode(
                    id=node_id,
                    title=heading,
                    level=level,
                    page_number=page.page_number,
                    summary=f"Section '{heading}' on Page {page.page_number} covering core topics."
                )
                nodes.append(node)

        # Fallback if no explicit headings matched
        if not nodes:
            for page in parsed_doc.pages:
                nodes.append(StructureNode(
                    id=f"node_{document_id}_p{page.page_number}",
                    title=f"Page {page.page_number} Content",
                    level=1,
                    page_number=page.page_number,
                    summary=f"Page {page.page_number} of {parsed_doc.filename}"
                ))

        return DocumentHierarchy(
            document_id=document_id,
            document_name=parsed_doc.filename,
            total_pages=parsed_doc.total_pages,
            nodes=nodes
        )

    def run_structure_aware_rag(
        self,
        request: ChatRequest,
        hierarchy: DocumentHierarchy,
        doc_chunks: List[DocumentChunk]
    ) -> ChatResponse:
        """
        PageIndex-style structure-aware retrieval: navigate the heading hierarchy to
        the section that best matches the question, take that section's chunks, then
        apply the same relevance gate + grounded generation + verification as the
        other modes. If no heading matches, every chunk of the document is ranked
        instead (rather than guessing the first section).
        """
        from app.rag.grounded_answer import answer_from_candidates
        from app.retrieval.bm25_search import tokenize

        start_time = time.time()
        trace_steps: List[RetrievalTraceStep] = []

        trace_steps.append(RetrievalTraceStep(
            step_number=1,
            title="PageIndex: Document Hierarchy Inspection",
            description=f"Loaded {len(hierarchy.nodes)} structural section nodes for '{hierarchy.document_name}'.",
            detail={"nodes_count": len(hierarchy.nodes)}
        ))

        # Match on content words only ("what", "the", "in" must not pick a section)
        query_terms = {t.rstrip("s") for t in tokenize(request.query) if len(t) > 2}
        matched_node: Optional[StructureNode] = None
        best_overlap = 0
        for node in hierarchy.nodes:
            title_terms = {t.rstrip("s") for t in tokenize(node.title) if len(t) > 2}
            overlap = len(query_terms & title_terms)
            if overlap > best_overlap:
                best_overlap = overlap
                matched_node = node

        if matched_node:
            title_lower = matched_node.title.lower()
            target_chunks = [
                c for c in doc_chunks
                if (c.section_heading and c.section_heading.lower() == title_lower)
                or (c.page_number == matched_node.page_number and c.section_heading
                    and title_lower in c.section_heading.lower())
            ] or [c for c in doc_chunks if c.page_number == matched_node.page_number]
            description = (
                f"Navigated to section '{matched_node.title}' (Page {matched_node.page_number}); "
                f"{len(target_chunks)} chunks in scope."
            )
            detail = {"target_section": matched_node.title, "target_page": matched_node.page_number,
                      "scoped_chunks": len(target_chunks)}
        else:
            target_chunks = list(doc_chunks)
            description = "No section heading matched the question; ranking all chunks of the document."
            detail = {"target_section": None, "scoped_chunks": len(target_chunks)}

        trace_steps.append(RetrievalTraceStep(
            step_number=2,
            title="PageIndex: Tree Navigation & Node Selection",
            description=description,
            detail=detail
        ))

        section_note = f" You navigated to section '{matched_node.title}'." if matched_node else ""
        return answer_from_candidates(
            request=request,
            candidates=target_chunks,
            llm_client=self.llm_client,
            mode=RetrievalMode.STRUCTURE_AWARE,
            trace_steps=trace_steps,
            start_time=start_time,
            system_instruction=(
                "You are IntelliDoc using structure-aware document navigation." + section_note + "\n"
                "Answer using only the retrieved context. If it does not contain the answer, say: "
                '"I could not find this information in the provided dataset." Do not invent facts.\n'
                "Cite sources inline with bracketed numbers such as [1]."
            ),
        )
