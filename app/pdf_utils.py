"""PDF text extraction + chunking.

Design decision: fixed-size character chunking with overlap (rather than
sentence/paragraph-aware splitting). It's simple, fast, and predictable —
good enough for a RAG demo. See README for the trade-off discussion.
"""
import fitz  # PyMuPDF

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def extract_text(pdf_bytes: bytes) -> str:
    """Extract raw text from a PDF's pages. Returns '' for scanned/image-only
    or empty PDFs (no embedded text layer) — caller decides how to handle that."""
    text_parts = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page in doc:
            text_parts.append(page.get_text())
    return "\n".join(text_parts).strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Simple sliding-window character chunker with overlap."""
    text = " ".join(text.split())  # normalize whitespace
    if not text:
        return []

    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(text[start:end])
        if end == n:
            break
        start = end - overlap
    return chunks