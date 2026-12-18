"""Vector storage on ChromaDB (cosine distance). In memory unless a path is given."""

from __future__ import annotations

import sqlite3
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

if sqlite3.sqlite_version_info < (3, 35, 0):  # ChromaDB's minimum; Debian 11 hosts ship an older one
    import pysqlite3

    sys.modules["sqlite3"] = pysqlite3

import chromadb
from chromadb.config import Settings as ChromaSettings

from voicerag.chunking import Chunk


@dataclass(frozen=True)
class DocumentInfo:
    doc_id: str
    doc_name: str
    chunk_count: int
    pages: int = 0  # number of the last page that has text


@dataclass(frozen=True)
class Hit:
    """One raw search result. distance is cosine distance: 0 identical, 1 unrelated."""

    chunk_id: str
    text: str
    metadata: dict
    distance: float


class VectorStore:
    def __init__(self, embed_model: str = "", path: str | Path | None = None, name: str | None = None) -> None:
        """path=None keeps everything in memory, in a collection with a random name.

        The random name is what separates browser sessions: in-memory clients share one database per process.
        `path` is for the evaluation scripts; the app never uses it.
        """
        chroma = ChromaSettings(anonymized_telemetry=False)
        if path is None:
            self._client = chromadb.EphemeralClient(settings=chroma)
        else:
            Path(path).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(path), settings=chroma)
        self.name = name or f"session-{uuid.uuid4().hex}"
        # embedding_function=None: vectors come from our embedding service,
        # so Chroma must not download or run its own default model.
        self._col = self._client.get_or_create_collection(
            self.name,
            metadata={"embed_model": embed_model or "unspecified"},
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )
        self.embed_model = self._col.metadata["embed_model"]
        if embed_model and self.embed_model != embed_model:
            raise ValueError(
                f"This index was built with '{self.embed_model}', not '{embed_model}'. "
                "Vectors from different models can't be compared: delete the index and build it again."
            )
        self._chunks: list[Hit] | None = None  # cache for all_chunks()

    def close(self) -> None:
        """Delete the collection and everything in it. Safe to call twice."""
        self._chunks = None
        try:
            self._client.delete_collection(self.name)
        except Exception:  # already deleted
            pass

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
        self._chunks = None
        self._col.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[c.metadata() for c in chunks],
        )

    def copy_document_to(self, doc_id: str, other: "VectorStore") -> int:
        """Copy a document's stored passages and vectors into another store, so it can be searched there without being
        read or embedded again. The two stores stay separate. Returns how many passages were copied."""
        if other.embed_model != self.embed_model:
            raise ValueError("Vectors from different embedding models can't be mixed.")
        res = self._col.get(where={"doc_id": doc_id}, include=["embeddings", "documents", "metadatas"])
        if not res["ids"]:
            return 0
        other._chunks = None
        other._col.upsert(ids=res["ids"], embeddings=res["embeddings"], documents=res["documents"], metadatas=res["metadatas"])
        return len(res["ids"])

    def delete_document(self, doc_id: str) -> int:
        """Remove every chunk of a document; returns how many were removed."""
        ids = self._col.get(where={"doc_id": doc_id}, include=[])["ids"]
        if ids:
            self._chunks = None
            self._col.delete(ids=ids)
        return len(ids)

    def all_chunks(self) -> list[Hit]:
        """Every stored chunk in reading order (distance 0). Used by keyword search and overviews."""
        if self._chunks is None:
            res = self._col.get(include=["documents", "metadatas"])
            hits = [Hit(i, d, m, 0.0) for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])]
            hits.sort(key=lambda h: (h.metadata["doc_id"], h.metadata["page"], h.metadata["chunk_index"]))
            self._chunks = hits
        return self._chunks

    def list_documents(self) -> list[DocumentInfo]:
        docs: dict[str, list] = {}
        for h in self.all_chunks():  # in page order, so the last one seen has the highest page
            entry = docs.setdefault(h.metadata["doc_id"], [h.metadata["doc_name"], 0, 0])
            entry[1:] = entry[1] + 1, h.metadata["page"]
        return sorted((DocumentInfo(i, *entry) for i, entry in docs.items()), key=lambda d: d.doc_name)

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
