"""PDF validation and page-aware text extraction. Works on bytes; nothing is written to disk."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_WORKER = Path(__file__).with_name("pdf_worker.py")
_SLOTS = threading.Semaphore(2)  # parse at most two PDFs at once; small hosts have little memory
# The worker gets only what Python needs to start, so API keys are never in its environment.
_WORKER_ENV = {k: v for k, v in os.environ.items() if k.upper() in {"PATH", "SYSTEMROOT", "SYSTEMDRIVE", "TEMP", "TMP", "LD_LIBRARY_PATH"}}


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


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_pdf(name: str, data: bytes, max_mb: int) -> None:
    """Cheap checks before parsing. Raises PDFReadError with a user-safe message."""
    if not name.lower().endswith(".pdf"):
        raise PDFReadError(f"Not a .pdf file: {name}")
    if not data:
        raise PDFReadError(f"File is empty: {name}")
    if len(data) > max_mb * 1024 * 1024:
        raise PDFReadError(f"File exceeds {max_mb} MB limit: {name}")
    # The extension can lie; real PDFs start with the %PDF magic bytes.
    if b"%PDF-" not in data[:1024]:
        raise PDFReadError(f"File content is not a PDF: {name}")


def _run_worker(data: bytes, max_pages: int, timeout_s: int) -> dict:
    # -I: isolated mode, so nothing from the current folder or PYTHON* variables is imported.
    command = [sys.executable, "-I", str(_WORKER), str(max_pages), str(timeout_s)]
    with _SLOTS:
        done = subprocess.run(command, input=data, capture_output=True, timeout=timeout_s, env=_WORKER_ENV)
    if done.returncode != 0:
        logger.warning("PDF worker ended with code %s", done.returncode)
        return {"error": "corrupt"}
    return json.loads(done.stdout)


def read_pdf_bytes(
    name: str, data: bytes, max_mb: int = 25, max_pages: int = 400, timeout_s: int = 60
) -> ExtractedDocument:
    """Validate a PDF and extract text per page.

    Raises PDFReadError for unreadable files and NoExtractableTextError for
    PDFs that open fine but contain no text (e.g. scanned images).
    """
    validate_pdf(name, data, max_mb)
    try:
        result = _run_worker(data, max_pages, timeout_s)
    except subprocess.TimeoutExpired:
        raise PDFReadError(f"Reading took longer than {timeout_s} seconds: {name}") from None
    except (OSError, ValueError):
        result = {"error": "corrupt"}

    if "error" in result:
        raise PDFReadError(
            {
                "password": f"PDF is password-protected: {name}",
                "pages": f"PDF has more than {max_pages} pages: {name}",
                "text": f"PDF contains too much text: {name}",
            }.get(result["error"], f"Could not parse PDF (corrupt?): {name}")
        )
    if not result["pages"]:
        raise NoExtractableTextError(f"No extractable text in {name}; it may be a scanned PDF (OCR needed).")

    logger.info("Read a PDF: %d/%d pages with text", len(result["pages"]), result["page_count"])
    return ExtractedDocument(
        name=name,
        doc_hash=hash_bytes(data),
        page_count=result["page_count"],
        pages=[PageText(number, text) for number, text in result["pages"]],
    )


def read_pdf(path: str | Path, max_mb: int = 25, **limits) -> ExtractedDocument:
    """Same, for a file on disk (scripts and evaluation)."""
    path = Path(path)
    if not path.is_file():
        raise PDFReadError(f"File not found: {path.name}")
    return read_pdf_bytes(path.name, path.read_bytes(), max_mb, **limits)
