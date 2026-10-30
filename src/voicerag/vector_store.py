"""Persistent vector storage on ChromaDB (cosine distance)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import chromadb

from voicerag.chunking import Chunk

logger = logging.getLogger(__name__)

COLLECTION = "voicerag_chunks"


@dataclass(frozen=True)
class DocumentInfo:
    doc_id: str
    doc_name: str
    chunk_count: int


@dataclass(frozen=True)
class Hit:
    """One raw search result. distance is cosine distance: 0 identical, 1 unrelated."""

    chunk_id: str
    text: str
    metadata: dict
    distance: float


class VectorStore:
    def __init__(self, path: str | Path | None = None, name: str = COLLECTION) -> None:
        """path=None gives an in-memory store (used in tests)."""
        if path is None:
            self._client = chromadb.EphemeralClient()
        else:
            Path(path).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(path))
        # embedding_function=None: we supply vectors ourselves from Ollama,
        # so Chroma must not download or run its own default model.
        self._col = self._client.get_or_create_collection(
            name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None
        )

    def count(self) -> int:
        return self._col.count()

    def has_document(self, doc_id: str) -> bool:
        return bool(self._col.get(where={"doc_id": doc_id}, limit=1, include=[])["ids"])

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Upsert: re-adding the same chunk_id overwrites instead of duplicating."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return
        self._col.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[c.metadata() for c in chunks],
        )

    def delete_document(self, doc_id: str) -> int:
        """Remove every chunk of a document; returns how many were removed."""
        ids = self._col.get(where={"doc_id": doc_id}, include=[])["ids"]
        if ids:
            self._col.delete(ids=ids)
        return len(ids)

    def all_chunks(self) -> list[Hit]:
        """Every stored chunk (distance 0). Used by keyword search and evaluation."""
        res = self._col.get(include=["documents", "metadatas"])
        return [Hit(i, d, m, 0.0) for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])]

    def list_documents(self) -> list[DocumentInfo]:
        metas = self._col.get(include=["metadatas"])["metadatas"] or []
        docs: dict[str, list] = {}
        for m in metas:
            entry = docs.setdefault(m["doc_id"], [m["doc_name"], 0])
            entry[1] += 1
        return sorted(
            (DocumentInfo(i, n, c) for i, (n, c) in docs.items()), key=lambda d: d.doc_name
        )

    def query(
        self, embedding: list[float], k: int, doc_ids: list[str] | None = None
    ) -> list[Hit]:
        """Nearest k chunks to `embedding`, optionally restricted to some documents."""
        total = self.count()
        if total == 0:
            return []
        where = None
        if doc_ids:
            where = {"doc_id": doc_ids[0]} if len(doc_ids) == 1 else {"doc_id": {"$in": doc_ids}}
        res = self._col.query(
            query_embeddings=[embedding], n_results=min(k, total), where=where
        )
        return [
            Hit(i, doc, meta, dist)
            for i, doc, meta, dist in zip(
                res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
            )
        ]
