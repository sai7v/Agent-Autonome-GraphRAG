"""
PDF Processing Module
Extracts text from PDF files with smart semantic chunking.
Preserves metadata (page numbers, section titles) for source citations.
"""

import fitz  # PyMuPDF
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from backend.config import settings


@dataclass
class TextChunk:
    """A chunk of text with metadata for citation."""
    id: str
    text: str
    doc_id: str
    doc_name: str
    page_number: int
    section: str = ""
    chunk_index: int = 0

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "doc_id": self.doc_id,
            "doc_name": self.doc_name,
            "page_number": self.page_number,
            "section": self.section,
            "chunk_index": self.chunk_index,
        }


@dataclass
class ProcessedDocument:
    """Result of processing a PDF."""
    doc_id: str
    doc_name: str
    total_pages: int
    chunks: list[TextChunk] = field(default_factory=list)
    full_text: str = ""


def extract_text_from_pdf(file_path: Path) -> list[dict]:
    """
    Extract text from a PDF file, page by page.
    Returns a list of dicts with 'page', 'text' keys.
    """
    doc = fitz.open(str(file_path))
    pages = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        if text.strip():
            pages.append({
                "page": page_num + 1,
                "text": text.strip(),
            })
    doc.close()
    return pages


def detect_sections(text: str) -> str:
    """
    Try to detect section headers in text.
    Returns the most recent section header found, or empty string.
    """
    lines = text.split("\n")
    for line in reversed(lines[:5]):  # Check first 5 lines
        line = line.strip()
        # Detect numbered sections: "1.", "1.1", "Chapter 1", etc.
        if re.match(r'^(\d+\.?\d*\.?\s+|Chapter\s+\d+|Section\s+\d+)', line, re.IGNORECASE):
            return line[:100]  # Truncate long headers
        # Detect ALL CAPS headers
        if line.isupper() and 3 < len(line) < 80:
            return line
    return ""


def smart_chunk_text(
    text: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
    min_chunk_size: int = None,
) -> list[str]:
    """
    Smart semantic chunking:
    - Splits on paragraph boundaries first
    - Falls back to sentence boundaries
    - Respects chunk_size limits with overlap
    """
    chunk_size = chunk_size or settings.CHUNK_SIZE
    chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
    min_chunk_size = min_chunk_size or settings.MIN_CHUNK_SIZE

    # Split into paragraphs (double newline)
    paragraphs = re.split(r'\n\s*\n', text)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]

    chunks = []
    current_chunk = ""

    for para in paragraphs:
        # If adding this paragraph would exceed chunk_size
        if len(current_chunk) + len(para) + 1 > chunk_size and current_chunk:
            chunks.append(current_chunk.strip())
            # Keep overlap from end of current chunk
            overlap_text = current_chunk[-chunk_overlap:] if chunk_overlap > 0 else ""
            current_chunk = overlap_text + " " + para
        else:
            current_chunk = (current_chunk + "\n\n" + para).strip()

    # Don't forget the last chunk
    if current_chunk.strip() and len(current_chunk.strip()) >= min_chunk_size:
        chunks.append(current_chunk.strip())
    elif current_chunk.strip() and chunks:
        # Append to last chunk if too small
        chunks[-1] = chunks[-1] + "\n\n" + current_chunk.strip()

    # Handle case where a single paragraph is too long -> split by sentences
    final_chunks = []
    for chunk in chunks:
        if len(chunk) > chunk_size * 1.5:
            sentences = re.split(r'(?<=[.!?])\s+', chunk)
            sub_chunk = ""
            for sentence in sentences:
                if len(sub_chunk) + len(sentence) + 1 > chunk_size and sub_chunk:
                    final_chunks.append(sub_chunk.strip())
                    overlap_text = sub_chunk[-chunk_overlap:] if chunk_overlap > 0 else ""
                    sub_chunk = overlap_text + " " + sentence
                else:
                    sub_chunk = (sub_chunk + " " + sentence).strip()
            if sub_chunk.strip():
                final_chunks.append(sub_chunk.strip())
        else:
            final_chunks.append(chunk)

    return final_chunks


def process_pdf(file_path: Path, doc_name: str) -> ProcessedDocument:
    """
    Full pipeline: PDF -> extract text -> smart chunk -> TextChunks with metadata.
    """
    doc_id = str(uuid.uuid4())[:8]

    # Extract text from each page
    pages = extract_text_from_pdf(file_path)

    if not pages:
        raise ValueError(f"No text could be extracted from {doc_name}")

    # Build full text
    full_text = "\n\n".join([p["text"] for p in pages])

    # Process each page and chunk
    all_chunks = []
    chunk_index = 0

    for page_data in pages:
        page_num = page_data["page"]
        page_text = page_data["text"]

        # Smart chunk this page's text
        text_chunks = smart_chunk_text(page_text)

        for chunk_text in text_chunks:
            section = detect_sections(chunk_text)
            chunk = TextChunk(
                id=f"{doc_id}_chunk_{chunk_index}",
                text=chunk_text,
                doc_id=doc_id,
                doc_name=doc_name,
                page_number=page_num,
                section=section,
                chunk_index=chunk_index,
            )
            all_chunks.append(chunk)
            chunk_index += 1

    return ProcessedDocument(
        doc_id=doc_id,
        doc_name=doc_name,
        total_pages=len(pages),
        chunks=all_chunks,
        full_text=full_text,
    )
