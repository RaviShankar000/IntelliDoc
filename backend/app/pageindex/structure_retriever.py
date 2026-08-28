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
        Executes PageIndex-style structure-aware retrieval.
        Navigates the document hierarchy to locate the matching section node,
        filters chunks to that section, and generates a targeted response.
        """
        start_time = time.time()
        trace_steps: List[RetrievalTraceStep] = []

        # Step 1: Document Tree Inspection
        trace_steps.append(RetrievalTraceStep(
            step_number=1,
            title="PageIndex: Document Hierarchy Inspection",
            description=f"Loaded {len(hierarchy.nodes)} structural section nodes for '{hierarchy.document_name}'.",
            detail={"nodes_count": len(hierarchy.nodes)}
        ))

        # Step 2: Target Node Matching
        query_words = set(request.query.lower().split())
        matched_node: Optional[StructureNode] = None
        best_overlap = 0

        for node in hierarchy.nodes:
            title_words = set(node.title.lower().split())
            overlap = len(query_words.intersection(title_words))
            if overlap > best_overlap:
                best_overlap = overlap
                matched_node = node

        if not matched_node and hierarchy.nodes:
            matched_node = hierarchy.nodes[0]

        matched_title = matched_node.title if matched_node else "General Document Body"
        matched_page = matched_node.page_number if matched_node else 1

        trace_steps.append(RetrievalTraceStep(
            step_number=2,
            title="PageIndex: Tree Navigation & Node Selection",
            description=f"Navigated document hierarchy to target section: '{matched_title}' (Page {matched_page}).",
            detail={"target_section": matched_title, "target_page": matched_page}
        ))

        # Step 3: Targeted Section Retrieval
        target_chunks = [
            c for c in doc_chunks 
            if c.page_number == matched_page or (c.section_heading and matched_title.lower() in c.section_heading.lower())
        ]
        if not target_chunks:
            target_chunks = doc_chunks[:3]

        trace_steps.append(RetrievalTraceStep(
            step_number=3,
            title="PageIndex: Section-Scoped Chunk Extraction",
            description=f"Extracted {len(target_chunks)} chunks scoped directly to targeted section.",
            detail={"scoped_chunks": len(target_chunks)}
        ))

        # Step 4: Answer Generation
        answer_text, citations = self.llm_client.generate_answer(
            query=request.query,
            context_chunks=target_chunks,
            system_instruction=(
                "You are an Assistant using PageIndex Structure-Aware Document Navigation.\n"
                f"You have navigated directly to section '{matched_title}'. Answer the question using this targeted section."
            )
        )

        trace_steps.append(RetrievalTraceStep(
            step_number=4,
            title="PageIndex: Answer Generation",
            description=f"Generated answer scoped to section '{matched_title}'.",
            detail={"citations": len(citations)}
        ))

        elapsed_ms = round((time.time() - start_time) * 1000, 2)

        tech_details = TechnicalDetails(
            user_query=request.query,
            llm_model=self.llm_client.model,
            verification_status="Structure-Aware Grounded",
            trace_steps=trace_steps,
            execution_time_ms=elapsed_ms
        )

        return ChatResponse(
            query=request.query,
            answer=answer_text,
            retrieval_mode=RetrievalMode.STRUCTURE_AWARE,
            citations=citations,
            retrieved_chunks=target_chunks,
            technical_details=tech_details,
            grounding_status=f"PageIndex Structure Scoped (Section: {matched_title})"
        )
