"""Pipelines: indexing (PDF -> vector store) and question answering."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

from voicerag.chunking import chunk_pages
from voicerag.config import Settings
from voicerag.embeddings import Embedder
from voicerag.generation import Answer, Generator
from voicerag.pdf_reader import read_pdf
from voicerag.retrieval import Retriever
from voicerag.text_cleaner import clean_pages
from voicerag.vector_store import VectorStore

logger = logging.getLogger(__name__)


def ask(
    question: str,
    retriever: Retriever,
    generator: Generator,
    history: list[dict] | None = None,
    doc_ids: list[str] | None = None,
) -> Answer:
    """Question-answering pipeline: (rewrite follow-up) -> retrieve -> generate.

    `history` is a list of {"role": "user"|"assistant", "content": str}.
    Retrieval uses the standalone question; the model still sees the original.
    """
    started = time.perf_counter()
    standalone = generator.condense_question(question, history or [])
    passages = retriever.retrieve(standalone, doc_ids=doc_ids)
    answer = generator.answer(question, passages, history, standalone_question=standalone)
    return replace(
        answer,
        latency_s=time.perf_counter() - started,
        standalone_question=standalone if standalone != question else "",
    )


def ask_stream(
    question: str,
    retriever: Retriever,
    generator: Generator,
    history: list[dict] | None = None,
    doc_ids: list[str] | None = None,
) -> Iterator[tuple[str, object]]:
    """Streaming version of ask(). Yields ("status", str), then the
    generator's ("thinking" | "token", ...) events, and finally ("done", Answer)."""
    started = time.perf_counter()
    if history:
        yield "status", "Understanding your question…"
    standalone = generator.condense_question(question, history or [])
    yield "status", "Searching documents…"
    passages = retriever.retrieve(standalone, doc_ids=doc_ids)
    yield "status", f"Reading {len(passages)} passages…" if passages else "No relevant passages found"
    for kind, payload in generator.stream_answer(question, passages, history, standalone):
        if kind == "done":
            payload = replace(
                payload,
                latency_s=time.perf_counter() - started,
                standalone_question=standalone if standalone != question else "",
            )
        yield kind, payload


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
