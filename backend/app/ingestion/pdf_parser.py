import re
import fitz  # PyMuPDF
from pathlib import Path
from typing import List, Dict, Any, Tuple

class ParsedPage:
    def __init__(self, page_number: int, text: str, headings: List[str]):
        self.page_number = page_number
        self.text = text
        self.headings = headings

class ParsedDocument:
    def __init__(self, file_path: str, filename: str, total_pages: int, pages: List[ParsedPage], metadata: Dict[str, Any]):
        self.file_path = file_path
        self.filename = filename
        self.total_pages = total_pages
        self.pages = pages
        self.metadata = metadata

def extract_headings_from_text(text: str) -> List[str]:
    """
    Extract headings and section titles from text using pattern matching.
    Looks for section numbers (e.g., '1. EXECUTIVE SUMMARY', 'SECTION 2'), ALL CAPS lines, etc.
    """
    headings = []
    lines = text.split('\n')
    heading_patterns = [
        r'^\d+(\.\d+)*\s+[A-Z0-9\s—\-\:\(\)]+$',  # 1. EXECUTIVE SUMMARY
        r'^(SECTION|CHAPTER)\s+\d+.*$',           # SECTION 2: FINANCIAL PERFORMANCE
        r'^[A-Z0-9\s—\-\:]{4,60}$'                 # ALL CAPS HEADINGS
    ]
    
    for line in lines:
        cleaned = line.strip()
        if not cleaned or len(cleaned) < 3 or len(cleaned) > 80:
            continue
        for pat in heading_patterns:
            if re.match(pat, cleaned):
                if cleaned not in headings:
                    headings.append(cleaned)
                break
    return headings

def parse_pdf(file_path: Path) -> ParsedDocument:
    """
    Parses a PDF file using PyMuPDF (fitz), preserving page-level text and metadata.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found at path: {file_path}")
        
    doc = fitz.open(str(file_path))
    pages: List[ParsedPage] = []
    
    for page_idx, page in enumerate(doc):
        page_num = page_idx + 1
        text = page.get_text("text") or ""
        headings = extract_headings_from_text(text)
        pages.append(ParsedPage(page_number=page_num, text=text.strip(), headings=headings))
        
    doc_metadata = {
        "title": doc.metadata.get("title", file_path.name),
        "author": doc.metadata.get("author", "Unknown"),
        "subject": doc.metadata.get("subject", ""),
        "keywords": doc.metadata.get("keywords", ""),
        "total_pages": len(doc)
    }
    
    doc.close()
    
    return ParsedDocument(
        file_path=str(file_path),
        filename=file_path.name,
        total_pages=len(pages),
        pages=pages,
        metadata=doc_metadata
    )
