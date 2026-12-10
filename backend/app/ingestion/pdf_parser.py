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

STANDARD_SECTION_HEADINGS = {
    'career objective', 'objective', 'professional summary', 'summary', 'profile', 'about me', 'executive summary',
    'education', 'academic background', 'qualifications', 'educational background', 'academics',
    'technical skills', 'skills', 'key skills', 'competencies', 'core competencies', 'skills & tools', 'areas of expertise',
    'experience', 'work experience', 'professional experience', 'employment history', 'internships', 'work history',
    'projects', 'academic projects', 'personal projects', 'key projects', 'notable projects', 'project work',
    'certifications', 'certificates', 'courses', 'training', 'licenses',
    'achievements', 'awards', 'honors', 'publications', 'patents', 'accomplishments',
    'extracurricular activities', 'extracurricular', 'leadership', 'volunteer', 'volunteering', 'interests', 'declaration'
}

def extract_headings_from_text(text: str) -> List[str]:
    """
    Extract headings and section titles from text using pattern matching.
    Recognizes standard section headings (case-insensitive), numbered sections, and ALL CAPS lines.
    """
    headings = []
    lines = text.split('\n')
    heading_patterns = [
        r'^\d+(\.\d+)*\s+[A-Za-z0-9\s—\-\:\(\)]+$',   # 1. EXECUTIVE SUMMARY or 1.1 Overview
        r'^(SECTION|CHAPTER|MODULE|PART)\s+\d+.*$',     # SECTION 2: FINANCIAL PERFORMANCE
        r'^[A-Z0-9\s—\-\:\(\)]{3,45}$'                 # ALL CAPS HEADINGS
    ]
    
    for line in lines:
        cleaned = line.strip()
        if not cleaned or len(cleaned) < 3 or len(cleaned) > 80:
            continue
        
        cleaned_norm = cleaned.lower().strip(':— -#')
        if cleaned_norm in STANDARD_SECTION_HEADINGS:
            if cleaned not in headings:
                headings.append(cleaned)
            continue

        for pat in heading_patterns:
            if re.match(pat, cleaned, re.IGNORECASE if 'SECTION' in pat else 0):
                if cleaned not in headings:
                    headings.append(cleaned)
                break
    return headings

def parse_pdf(file_path: Path, max_pages: int = 50) -> ParsedDocument:
    """
    Parses a PDF file using PyMuPDF (fitz), preserving page-level text and metadata.
    Checks document page count upfront to avoid heavy memory allocation on large files.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found at path: {file_path}")
        
    if file_path.stat().st_size == 0:
        raise ValueError("The PDF file is empty.")
    try:
        doc = fitz.open(str(file_path))
    except Exception:
        raise ValueError("This file is not a valid PDF (it may be corrupted or password-protected).")
    if doc.needs_pass:
        doc.close()
        raise ValueError("This PDF is password-protected. Please upload an unlocked copy.")
    total_doc_pages = len(doc)
    if total_doc_pages > max_pages:
        doc.close()
        raise ValueError(f"Document contains {total_doc_pages} pages, which exceeds the {max_pages}-page limit. Please upload a document with {max_pages} pages or fewer.")

    pages: List[ParsedPage] = []
    
    for page_idx, page in enumerate(doc):
        page_num = page_idx + 1
        text = page.get_text("text") or ""
        # Replace private-use font bullet glyphs (e.g. Wingdings \uf0b7 -> ▯) with clean bullet points
        text = re.sub(r"[\ue000-\uf8ff]+", "•", text)
        headings = extract_headings_from_text(text)
        pages.append(ParsedPage(page_number=page_num, text=text.strip(), headings=headings))
        
    doc_metadata = {
        "title": doc.metadata.get("title", file_path.name),
        "author": doc.metadata.get("author", "Unknown"),
        "subject": doc.metadata.get("subject", ""),
        "keywords": doc.metadata.get("keywords", ""),
        "total_pages": len(pages)
    }
    
    doc.close()

    if not any(p.text for p in pages):
        raise ValueError(
            "No extractable text found in this PDF. It may be a scanned image; "
            "please upload a text-based PDF (OCR is not supported)."
        )

    return ParsedDocument(
        file_path=str(file_path),
        filename=file_path.name,
        total_pages=len(pages),
        pages=pages,
        metadata=doc_metadata
    )
