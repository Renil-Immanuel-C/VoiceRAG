"""PDF validation and page-aware text extraction."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import pymupdf

logger = logging.getLogger(__name__)

MIN_PAGE_CHARS = 1  # a page with fewer non-space characters counts as empty


class PDFReadError(Exception):
    """The file is not a readable PDF (missing, wrong type, corrupt, encrypted, too big)."""


class NoExtractableTextError(PDFReadError):
    """A valid PDF with no text layer, typically a scan that needs OCR."""


@dataclass(frozen=True)
class PageText:
    page: int  # 1-based, matches what the user sees in a PDF viewer
    text: str


@dataclass(frozen=True)
class ExtractedDocument:
    name: str  # file name, e.g. "sample.pdf"
    doc_hash: str  # SHA-256 of file bytes; identifies the content, not the name
    page_count: int  # total pages in the PDF (including empty ones)
    pages: list[PageText]  # only pages that contain text


def hash_file(path: Path) -> str:
    """SHA-256 of the file contents, read in blocks so large files stay cheap."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validate_pdf(path: Path, max_mb: int = 50) -> None:
    """Cheap checks before parsing. Raises PDFReadError with a user-safe message."""
    if not path.is_file():
        raise PDFReadError(f"File not found: {path.name}")
    if path.suffix.lower() != ".pdf":
        raise PDFReadError(f"Not a .pdf file: {path.name}")
    size = path.stat().st_size
    if size == 0:
        raise PDFReadError(f"File is empty: {path.name}")
    if size > max_mb * 1024 * 1024:
        raise PDFReadError(f"File exceeds {max_mb} MB limit: {path.name}")
    with path.open("rb") as f:
        # The extension can lie; real PDFs start with the %PDF magic bytes.
        if b"%PDF-" not in f.read(1024):
            raise PDFReadError(f"File content is not a PDF: {path.name}")


def read_pdf(path: str | Path, max_mb: int = 50) -> ExtractedDocument:
    """Validate a PDF and extract text per page.

    Raises PDFReadError for unreadable files and NoExtractableTextError for
    PDFs that open fine but contain no text (e.g. scanned images).
    """
    path = Path(path)
    validate_pdf(path, max_mb)

    try:
        with pymupdf.open(path) as pdf:
            if pdf.needs_pass:
                raise PDFReadError(f"PDF is password-protected: {path.name}")
            pages = []
            for number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                if len(text) >= MIN_PAGE_CHARS:
                    pages.append(PageText(page=number, text=text))
            page_count = len(pdf)
    except PDFReadError:
        raise
    except Exception as exc:  # pymupdf raises several error types for corrupt files
        logger.warning("Failed to parse %s: %s", path.name, exc)
        raise PDFReadError(f"Could not parse PDF (corrupt?): {path.name}") from exc

    if not pages:
        raise NoExtractableTextError(
            f"No extractable text in {path.name}; it may be a scanned PDF (OCR needed)."
        )

    logger.info("Read %s: %d/%d pages with text", path.name, len(pages), page_count)
    return ExtractedDocument(
        name=path.name, doc_hash=hash_file(path), page_count=page_count, pages=pages
    )
