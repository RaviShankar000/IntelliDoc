"""One entry point for turning an uploaded file into chunks, used by both the
FastAPI backend and the Streamlit app."""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from app.config import settings
from app.ingestion.chunker import DocumentChunker
from app.ingestion.dataset_parser import parse_dataset
from app.ingestion.pdf_parser import parse_pdf
from app.models.schemas import ChunkingStrategy, DocumentChunk

SUPPORTED_EXTENSIONS = {".pdf", ".csv", ".json"}
MAX_PDF_PAGES = 50


@dataclass
class LoadedDocument:
    chunks: List[DocumentChunk]
    file_type: str                      # "pdf", "csv" or "json"
    total_units: int                    # pages for a PDF, clean rows for a dataset
    cleaning_stats: Optional[Dict[str, int]]  # datasets only (raw/missing/duplicate/clean rows)
    preview: pd.DataFrame               # cleaned rows, or one row per PDF chunk


def load_document(file_path: Path, doc_id: str, display_name: str) -> LoadedDocument:
    """Parse, clean and chunk a PDF, CSV or JSON file. Raises ValueError with a
    user-facing message for unsupported or unreadable files."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        parsed = parse_pdf(file_path, max_pages=MAX_PDF_PAGES)
        chunker = DocumentChunker(chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP)
        chunks = chunker.chunk_document(doc_id, parsed, ChunkingStrategy.FIXED_SIZE)
        for c in chunks:  # cite the user's file name, not the stored file name
            c.document_name = display_name
        preview = pd.DataFrame(
            [{"page": c.page_number, "section": c.section_heading or "", "text": c.text} for c in chunks]
        )
        return LoadedDocument(chunks, "pdf", parsed.total_pages, None, preview)

    if suffix in {".csv", ".json"}:
        chunks, stats, df = parse_dataset(document_id=doc_id, file_path=file_path, display_name=display_name)
        return LoadedDocument(chunks, suffix.lstrip("."), stats["clean_rows"], stats, df)

    raise ValueError(f"Unsupported file type '{suffix}'. Please upload a PDF, CSV or JSON file.")
