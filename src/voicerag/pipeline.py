"""Pipelines: indexing (PDF -> vector store) and question answering."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

from voicerag.chunking import chunk_pages
from voicerag.config import Settings
from voicerag.embeddings import Embedder
from voicerag.generation import READ_ABOUT, READ_FULL, READ_SAMPLE, READ_SECTION, Answer, Generator
from voicerag.pdf_reader import PDFReadError, hash_bytes, read_pdf_bytes
from voicerag.retrieval import RetrievedChunk, Retriever
from voicerag.text_cleaner import clean_pages
from voicerag.understanding import Request, mentions_document, read_request
from voicerag.vector_store import DocumentInfo, VectorStore

logger = logging.getLogger(__name__)


OPENING_CHARS = 160  # of each document, shown to the small model so it can tell the documents apart


@dataclass(frozen=True)
class Evidence:
    """What the answer will be based on."""

    question: str  # readable without the conversation
    passages: list[RetrievedChunk] = field(default_factory=list)
    guidance: str = ""  # tells the model what the passages are, if they didn't come from a search
    note: str = ""  # tells the reader the same
    reply: str = ""  # a complete answer that needs no model


def _list_documents(docs: list[DocumentInfo]) -> str:
    names = "\n".join(f"- {d.doc_name} ({d.pages} page{'s' * (d.pages != 1)})" for d in docs)
    return f"You have added {len(docs)} document{'s' * (len(docs) != 1)} to this chat:\n\n{names}"


def gather(
    question: str, retriever: Retriever, generator: Generator, history: list[dict], doc_ids: list[str] | None
) -> Iterator[tuple[str, object]]:
    """Work out what is wanted and collect the passages for it. Yields ("status", str), then ("evidence", Evidence).

    Clear requests cost no extra model call. The small model is asked when a question is a follow-up, talks about a
    document or a part of one, or finds nothing.
    """
    docs = [d for d in retriever.store.list_documents() if not doc_ids or d.doc_id in doc_ids]
    if not docs:
        yield "evidence", Evidence(question)
        return

    def understand() -> Request:
        openings: dict[str, str] = {}
        for h in retriever.store.all_chunks():
            openings.setdefault(h.metadata["doc_id"], h.text[:OPENING_CHARS])
        return generator.understand(question, history, docs, openings)

    request = read_request(question, docs, follow_up=bool(history))
    if not request and (history or mentions_document(question, docs)):
        yield "status", "Understanding your question"
        request = understand()
    if not request:
        yield "status", "Searching your documents"
        if found := retriever.search(question, doc_ids=doc_ids):
            yield "evidence", Evidence(question, found)
            return
        yield "status", "No direct match. Taking a closer look"
        request = understand()

    ids = list(request.doc_ids) or doc_ids
    chosen = [d for d in docs if not ids or d.doc_id in ids]
    if request.kind == "list":
        yield "evidence", Evidence(question, reply=_list_documents(docs))
    elif request.kind == "whole":
        yield "status", "Reading across your documents"
        found, total = retriever.overview(ids), sum(d.chunk_count for d in chosen)
        if retriever.is_short(ids):
            yield "evidence", Evidence(question, found, READ_FULL, "Read the complete text")
        else:
            note = f"Based on {len(found)} of {total} passages from across the text, not all of it"
            yield "evidence", Evidence(question, found, READ_SAMPLE, note)
    elif request.kind == "section" and request.pages:
        yield "status", "Opening the page"
        found = retriever.pages(request.pages, ids)
        missing = f"I found no text there. The last page with text is page {max(d.pages for d in chosen)}."
        yield "evidence", Evidence(question, found, READ_SECTION, reply="" if found else missing)
    elif request.kind == "section":
        yield "status", "Finding that section"
        yield "evidence", Evidence(request.question, retriever.section(request.topic or request.question, ids), READ_SECTION)
    elif request.kind == "about":
        yield "status", "Checking the document's details"
        yield "evidence", Evidence(request.question, retriever.edges(ids), READ_ABOUT)
    else:
        yield "status", "Searching your documents"
        found = retriever.search(request.question, doc_ids=ids)
        # A question about the documents may use other words than they do. A short text can simply be read.
        if not found and request.kind == "search" and retriever.is_short(ids):
            found = retriever.overview(ids)
        yield "evidence", Evidence(request.question, found)


def _finish(answer: Answer, question: str, evidence: Evidence, started: float) -> Answer:
    return replace(
        answer,
        latency_s=time.perf_counter() - started,
        standalone_question=evidence.question if evidence.question != question else "",
        note=evidence.note,
    )


def ask(
    question: str,
    retriever: Retriever,
    generator: Generator,
    history: list[dict] | None = None,
    doc_ids: list[str] | None = None,
) -> Answer:
    """Question-answering pipeline: understand the request -> collect passages -> generate.

    `history` is a list of {"role": "user"|"assistant", "content": str}.
    Retrieval uses the standalone question; the model still sees the original.
    """
    started = time.perf_counter()
    *_, (_, evidence) = gather(question, retriever, generator, history or [], doc_ids)
    if evidence.reply:
        answer = Answer(evidence.reply, [], [], grounded=False)
    else:
        answer = generator.answer(question, evidence.passages, history, evidence.question, evidence.guidance)
    return _finish(answer, question, evidence, started)


def ask_stream(
    question: str,
    retriever: Retriever,
    generator: Generator,
    history: list[dict] | None = None,
    doc_ids: list[str] | None = None,
) -> Iterator[tuple[str, object]]:
    """Streaming version of ask(). Yields ("status", str) as each step really starts, then the
    generator's ("thinking" | "token", ...) events, and finally ("done", Answer)."""
    started = time.perf_counter()
    evidence = Evidence(question)
    for kind, payload in gather(question, retriever, generator, history or [], doc_ids):
        if kind == "evidence":
            evidence = payload
        else:
            yield kind, payload
    if evidence.reply:
        yield "done", _finish(Answer(evidence.reply, [], [], grounded=False), question, evidence, started)
        return
    count = len(evidence.passages)
    yield "status", f"Evaluating the evidence: {count} passage{'s' * (count != 1)}" if count else "No relevant passages found"
    for kind, payload in generator.stream_answer(question, evidence.passages, history, evidence.question, evidence.guidance):
        yield kind, _finish(payload, question, evidence, started) if kind == "done" else payload


@dataclass(frozen=True)
class IndexResult:
    doc_id: str
    doc_name: str
    chunk_count: int
    already_indexed: bool  # True if the same content was in the store; nothing was done
    page_count: int = 0  # all pages of the PDF, empty ones included; 0 when it was already indexed


def index_pdf_bytes(
    name: str,
    data: bytes,
    settings: Settings,
    embedder: Embedder,
    store: VectorStore,
    on_progress: Callable[[int, int], None] | None = None,
    on_stage: Callable[[str], None] = lambda stage: None,
) -> IndexResult:
    """Index one PDF. Raises PDFReadError / EmbeddingError on failure.

    Duplicate detection is by content hash, so a renamed copy is also skipped.
    `on_stage` is called with "extracting", "embedding" and "storing" when that work starts, and
    `on_progress` with (passages embedded so far, total).
    """
    doc_hash = hash_bytes(data)
    if store.has_document(doc_hash):
        return IndexResult(doc_hash, name, 0, already_indexed=True)

    on_stage("extracting")
    doc = read_pdf_bytes(name, data, settings.max_pdf_mb, settings.max_pages, settings.pdf_timeout_s)
    pages = clean_pages(doc.pages)
    chunks = chunk_pages(pages, doc.doc_hash, doc.name, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise PDFReadError(f"No usable text found in {name}")
    if len(chunks) > settings.max_chunks:
        raise PDFReadError(f"This PDF is too long to index ({len(chunks)} passages, limit {settings.max_chunks}): {name}")
    on_stage("embedding")
    embeddings = embedder.embed_documents([c.text for c in chunks], on_progress)
    on_stage("storing")
    store.add_chunks(chunks, embeddings)  # only after embedding fully succeeded, so no half-indexed documents
    logger.info("Indexed a document: %d chunks", len(chunks))
    return IndexResult(doc.doc_hash, doc.name, len(chunks), already_indexed=False, page_count=doc.page_count)


def index_pdf(path: str | Path, settings: Settings, embedder: Embedder, store: VectorStore) -> IndexResult:
    """Same, for a file on disk (scripts and evaluation)."""
    path = Path(path)
    if not path.is_file():
        raise PDFReadError(f"File not found: {path.name}")
    return index_pdf_bytes(path.name, path.read_bytes(), settings, embedder, store)
