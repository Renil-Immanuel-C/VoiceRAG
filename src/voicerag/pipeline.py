"""Ingestion pipeline: PDF file -> chunks -> vectors -> vector store."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from voicerag.chunking import chunk_pages
from voicerag.config import Settings
from voicerag.embeddings import Embedder
from voicerag.pdf_reader import read_pdf
from voicerag.text_cleaner import clean_pages
from voicerag.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IndexResult:
    doc_id: str
    doc_name: str
    chunk_count: int
    already_indexed: bool  # True if the same content was in the store; nothing was done


def index_pdf(
    path: str | Path, settings: Settings, embedder: Embedder, store: VectorStore
) -> IndexResult:
    """Index one PDF. Raises PDFReadError / EmbeddingError on failure.

    Duplicate detection is by content hash, so a renamed copy is also skipped.
    """
    doc = read_pdf(path, settings.max_pdf_mb)
    if store.has_document(doc.doc_hash):
        logger.info("Skipping %s: already indexed", doc.name)
        return IndexResult(doc.doc_hash, doc.name, 0, already_indexed=True)

    pages = clean_pages(doc.pages)
    chunks = chunk_pages(pages, doc.doc_hash, doc.name, settings.chunk_size, settings.chunk_overlap)
    embeddings = embedder.embed_documents([c.text for c in chunks])
    store.add_chunks(chunks, embeddings)  # only after embedding fully succeeded
    logger.info("Indexed %s: %d chunks", doc.name, len(chunks))
    return IndexResult(doc.doc_hash, doc.name, len(chunks), already_indexed=False)
