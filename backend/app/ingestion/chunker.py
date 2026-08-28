import uuid
import datetime
import re
from typing import List, Optional, Tuple
from app.ingestion.pdf_parser import ParsedDocument
from app.models.schemas import DocumentChunk, ChunkingStrategy

class DocumentChunker:
    def __init__(self, chunk_size: int = 600, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(
        self,
        document_id: str,
        parsed_doc: ParsedDocument,
        strategy: ChunkingStrategy = ChunkingStrategy.FIXED_SIZE
    ) -> List[DocumentChunk]:
        """
        Chunks a parsed PDF document according to the specified chunking strategy while strictly
        preserving page numbers, document names, and section headings.
        """
        chunks: List[DocumentChunk] = []

        if strategy == ChunkingStrategy.STRUCTURE_AWARE or strategy == ChunkingStrategy.SEMANTIC:
            chunks = self._chunk_by_structure(document_id, parsed_doc)
        else:
            chunks = self._chunk_fixed_recursive(document_id, parsed_doc)

        return chunks

    def _chunk_fixed_recursive(self, document_id: str, parsed_doc: ParsedDocument) -> List[DocumentChunk]:
        chunks: List[DocumentChunk] = []
        
        for page in parsed_doc.pages:
            page_text = page.text
            if not page_text:
                continue

            page_headings_set = set(page.headings or [])
            lines = page_text.split('\n')
            
            # Group lines into section blocks
            sections: List[Tuple[str, List[str]]] = []
            cur_heading = page.headings[0] if page.headings else f"Page {page.page_number}"
            cur_lines: List[str] = []

            for line in lines:
                cleaned_line = line.strip()
                if not cleaned_line:
                    continue

                if cleaned_line in page_headings_set:
                    if cur_lines:
                        sections.append((cur_heading, cur_lines))
                        cur_lines = []
                    cur_heading = cleaned_line
                else:
                    cur_lines.append(cleaned_line)

            if cur_lines:
                sections.append((cur_heading, cur_lines))

            # Process each section into appropriately sized chunks
            for heading, sec_lines in sections:
                sec_text = "\n".join(sec_lines).strip()
                if not sec_text:
                    continue

                # If section text fits within chunk_size, keep as 1 cohesive chunk
                if len(sec_text) <= self.chunk_size:
                    chunk_text = f"[{heading.upper()}]\n{sec_text}" if heading and not sec_text.startswith(f"[{heading.upper()}]") else sec_text
                    chunks.append(DocumentChunk(
                        chunk_id=f"{document_id}_p{page.page_number}_c{len(chunks)+1}",
                        document_id=document_id,
                        document_name=parsed_doc.filename,
                        page_number=page.page_number,
                        text=chunk_text.strip(),
                        section_heading=heading,
                        char_count=len(chunk_text.strip())
                    ))
                else:
                    # Split longer section along double-newlines or sentences
                    sub_parts = self._split_text_by_boundaries(sec_text, self.chunk_size, self.chunk_overlap)
                    for sub in sub_parts:
                        sub_clean = sub.strip()
                        if not sub_clean:
                            continue
                        chunk_text = f"[{heading.upper()}]\n{sub_clean}" if heading and not sub_clean.startswith(f"[{heading.upper()}]") else sub_clean
                        chunks.append(DocumentChunk(
                            chunk_id=f"{document_id}_p{page.page_number}_c{len(chunks)+1}",
                            document_id=document_id,
                            document_name=parsed_doc.filename,
                            page_number=page.page_number,
                            text=chunk_text.strip(),
                            section_heading=heading,
                            char_count=len(chunk_text.strip())
                        ))

        return chunks

    def _split_text_by_boundaries(self, text: str, max_size: int, overlap: int) -> List[str]:
        """
        Splits long text along sentence or paragraph boundaries rather than slicing mid-word.
        """
        paragraphs = text.split("\n\n")
        parts: List[str] = []
        cur_part = ""

        for para in paragraphs:
            para_clean = para.strip()
            if not para_clean:
                continue

            if len(para_clean) <= max_size:
                if len(cur_part) + len(para_clean) + 2 <= max_size:
                    cur_part = f"{cur_part}\n\n{para_clean}" if cur_part else para_clean
                else:
                    if cur_part:
                        parts.append(cur_part)
                    cur_part = para_clean
            else:
                # Split large paragraph by sentences
                sentences = re.split(r'(?<=[.!?])\s+', para_clean)
                for sent in sentences:
                    sent_clean = sent.strip()
                    if not sent_clean:
                        continue
                    if len(cur_part) + len(sent_clean) + 1 <= max_size:
                        cur_part = f"{cur_part} {sent_clean}" if cur_part else sent_clean
                    else:
                        if cur_part:
                            parts.append(cur_part)
                        cur_part = sent_clean

        if cur_part:
            parts.append(cur_part)

        return parts if parts else [text[:max_size]]

    def _chunk_by_structure(self, document_id: str, parsed_doc: ParsedDocument) -> List[DocumentChunk]:
        """
        Structure-aware chunking that splits text cleanly along section heading boundaries.
        """
        chunks: List[DocumentChunk] = []

        for page in parsed_doc.pages:
            lines = page.text.split('\n')
            current_heading = page.headings[0] if page.headings else f"Page {page.page_number}"
            section_buffer = []

            for line in lines:
                cleaned_line = line.strip()
                if not cleaned_line:
                    continue

                if cleaned_line in page.headings:
                    if section_buffer:
                        full_sec_text = "\n".join(section_buffer).strip()
                        if full_sec_text:
                            chunks.append(DocumentChunk(
                                chunk_id=f"{document_id}_p{page.page_number}_c{len(chunks)+1}",
                                document_id=document_id,
                                document_name=parsed_doc.filename,
                                page_number=page.page_number,
                                text=full_sec_text,
                                section_heading=current_heading,
                                char_count=len(full_sec_text)
                            ))
                        section_buffer = []
                    current_heading = cleaned_line

                section_buffer.append(cleaned_line)

            if section_buffer:
                full_sec_text = "\n".join(section_buffer).strip()
                if full_sec_text:
                    chunks.append(DocumentChunk(
                        chunk_id=f"{document_id}_p{page.page_number}_c{len(chunks)+1}",
                        document_id=document_id,
                        document_name=parsed_doc.filename,
                        page_number=page.page_number,
                        text=full_sec_text,
                        section_heading=current_heading,
                        char_count=len(full_sec_text)
                    ))

        return chunks if chunks else self._chunk_fixed_recursive(document_id, parsed_doc)

    def _split_text_by_length(self, text: str, max_size: int, overlap: int) -> List[str]:
        parts = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + max_size, text_len)
            parts.append(text[start:end])
            if end == text_len:
                break
            start += (max_size - overlap)

        return parts
