import uuid
import datetime
from typing import List, Optional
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

            current_heading = page.headings[0] if page.headings else None

            # Recursive splitting logic based on paragraphs/sentences
            paragraphs = page_text.split("\n\n")
            current_chunk_text = ""
            
            for para in paragraphs:
                para_clean = para.strip()
                if not para_clean:
                    continue

                # If paragraph itself is longer than chunk_size, split by sentences/spaces
                if len(para_clean) > self.chunk_size:
                    sub_parts = self._split_text_by_length(para_clean, self.chunk_size, self.chunk_overlap)
                    for sub in sub_parts:
                        chunk_obj = DocumentChunk(
                            chunk_id=f"{document_id}_p{page.page_number}_c{len(chunks)+1}",
                            document_id=document_id,
                            document_name=parsed_doc.filename,
                            page_number=page.page_number,
                            text=sub.strip(),
                            section_heading=current_heading,
                            char_count=len(sub.strip())
                        )
                        chunks.append(chunk_obj)
                else:
                    if len(current_chunk_text) + len(para_clean) + 2 <= self.chunk_size:
                        if current_chunk_text:
                            current_chunk_text += "\n\n" + para_clean
                        else:
                            current_chunk_text = para_clean
                    else:
                        if current_chunk_text:
                            chunk_obj = DocumentChunk(
                                chunk_id=f"{document_id}_p{page.page_number}_c{len(chunks)+1}",
                                document_id=document_id,
                                document_name=parsed_doc.filename,
                                page_number=page.page_number,
                                text=current_chunk_text.strip(),
                                section_heading=current_heading,
                                char_count=len(current_chunk_text.strip())
                            )
                            chunks.append(chunk_obj)
                        current_chunk_text = para_clean

            if current_chunk_text:
                chunk_obj = DocumentChunk(
                    chunk_id=f"{document_id}_p{page.page_number}_c{len(chunks)+1}",
                    document_id=document_id,
                    document_name=parsed_doc.filename,
                    page_number=page.page_number,
                    text=current_chunk_text.strip(),
                    section_heading=current_heading,
                    char_count=len(current_chunk_text.strip())
                )
                chunks.append(chunk_obj)

        return chunks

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
