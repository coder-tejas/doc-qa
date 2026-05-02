"""
services/pdf_service.py
-----------------------
PDF text extraction (pdfplumber) and sentence-aware chunking.

Each chunk keeps its source page number — this is what lets us show
"p.3" next to answers, which the other implementation doesn't have.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pdfplumber

from app.config import settings

logger = logging.getLogger(__name__)


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be read."""


class EmptyPDFError(PDFProcessingError):
    """Raised when a PDF has no extractable text (e.g. scanned)."""


# -----------------------------------------------------------------------
# Extraction
# -----------------------------------------------------------------------

def extract_pages(pdf_path: Path) -> list[dict]:
    """Return a list of {page, text} dicts for each non-empty page."""
    logger.debug(f"[pdf_service] Extracting pages from {pdf_path}")
    try:
        pages = []
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                raw = page.extract_text() or ""
                cleaned = _clean(raw)
                if cleaned:
                    pages.append({"page": i, "text": cleaned})
        logger.debug(f"[pdf_service] Extracted {len(pages)} non-empty pages")
        return pages
    except Exception as exc:
        raise PDFProcessingError(f"Could not read PDF: {exc}") from exc


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    # Strip zero-width and other invisible chars
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    # Repair hyphenated line breaks (e.g. "trans-\nformer" → "transformer")
    text = re.sub(r"-\s*\n\s*", "", text)
    # Drop standalone page numbers BEFORE collapsing whitespace (they live on their own lines)
    lines = [l for l in text.splitlines() if not (l.strip().isdigit() and len(l.strip()) <= 4)]
    text = " ".join(lines)
    text = re.sub(r"\s+", " ", text)
    # Normalize curly quotes
    text = text.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return text.strip()


# -----------------------------------------------------------------------
# Chunking
# -----------------------------------------------------------------------

def chunk_pages(doc_id: str, pages: list[dict]) -> list[dict]:
    """
    Sentence-aware sliding window chunking.
    Each chunk: {chunk_id, doc_id, page, text}
    """
    logger.debug(f"[pdf_service] Chunking {len(pages)} pages, chunk_size={settings.chunk_size}, overlap={settings.chunk_overlap}")
    chunks: list[dict] = []
    idx = 0

    for page_data in pages:
        page_num = page_data["page"]
        sentences = _split_sentences(page_data["text"])

        buffer: list[str] = []
        buf_len = 0

        for sent in sentences:
            sent_len = len(sent)
            if buf_len + sent_len > settings.chunk_size and buffer:
                chunks.append({
                    "chunk_id": f"{doc_id}_{idx}",
                    "doc_id": doc_id,
                    "page": page_num,
                    "text": " ".join(buffer),
                })
                idx += 1
                # slide: drop from front until within overlap budget
                while buffer and buf_len > settings.chunk_overlap:
                    removed = buffer.pop(0)
                    buf_len -= len(removed)

            buffer.append(sent)
            buf_len += sent_len

        if buffer:
            chunks.append({
                "chunk_id": f"{doc_id}_{idx}",
                "doc_id": doc_id,
                "page": page_num,
                "text": " ".join(buffer),
            })
            idx += 1

    logger.debug(f"[pdf_service] Created {len(chunks)} chunks from {len(pages)} pages")
    return chunks


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]
