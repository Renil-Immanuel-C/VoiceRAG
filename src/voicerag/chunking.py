"""Sentence-aware chunking with overlap and deterministic chunk IDs."""

from __future__ import annotations

import re
from dataclasses import dataclass

from voicerag.pdf_reader import PageText

# Split after . ! ? followed by whitespace, or at paragraph breaks.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # deterministic: same file + settings -> same IDs
    doc_id: str  # content hash of the source PDF
    doc_name: str
    page: int  # 1-based source page
    chunk_index: int  # position within the page
    text: str

    def metadata(self) -> dict[str, str | int]:
        """Flat metadata dict, the shape ChromaDB stores next to each vector."""
        return {
            "doc_id": self.doc_id,
            "doc_name": self.doc_name,
            "page": self.page,
            "chunk_index": self.chunk_index,
        }


def _split_long(sentence: str, size: int) -> list[str]:
    """Break a sentence longer than `size` at word boundaries (last resort)."""
    pieces, current = [], ""
    for word in sentence.split():
        while len(word) > size:  # a single "word" longer than a chunk (URLs, hashes)
            if current:
                pieces.append(current)
                current = ""
            pieces.append(word[:size])
            word = word[size:]
        if current and len(current) + 1 + len(word) > size:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        pieces.append(current)
    return pieces


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Pack sentences greedily into chunks of at most `size` characters.

    Each new chunk starts with the last sentences of the previous one (up to
    `overlap` characters), so an idea cut at a boundary appears whole in at
    least one chunk.
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")

    sentences: list[str] = []
    for s in _SENTENCE_SPLIT.split(text):
        s = " ".join(s.split())
        if s:
            sentences.extend(_split_long(s, size) if len(s) > size else [s])

    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for s in sentences:
        if current and length + 1 + len(s) > size:
            chunks.append(" ".join(current))
            tail: list[str] = []
            tail_len = 0
            for prev in reversed(current):  # walk back to collect overlap sentences
                if tail_len + len(prev) + 1 > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev) + 1
            current, length = tail, sum(len(t) + 1 for t in tail) - (1 if tail else 0)
            if current and length + 1 + len(s) > size:  # overlap would overflow: drop it
                current, length = [], 0
        length += len(s) + (1 if current else 0)
        current.append(s)
    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if any(ch.isalnum() for ch in c)]


def chunk_pages(
    pages: list[PageText], doc_id: str, doc_name: str, size: int = 800, overlap: int = 150
) -> list[Chunk]:
    """Chunk each page separately so every chunk maps to exactly one page.

    Trade-off: an idea spanning a page break is split in two. We accept this
    because accurate page citations matter more for this project.
    """
    chunks = []
    for page in pages:
        for index, text in enumerate(split_text(page.text, size, overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id[:16]}-p{page.page:04d}-c{index:03d}",
                    doc_id=doc_id,
                    doc_name=doc_name,
                    page=page.page,
                    chunk_index=index,
                    text=text,
                )
            )
    return chunks
