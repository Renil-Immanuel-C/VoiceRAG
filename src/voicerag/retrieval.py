"""Question -> ranked, source-tagged passages."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from voicerag.embeddings import Embedder
from voicerag.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    doc_name: str
    doc_id: str
    page: int
    score: float  # cosine similarity = 1 - cosine distance; higher is better


class Retriever:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        top_k: int = 4,
        min_score: float = 0.0,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.min_score = min_score

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        min_score: float | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the question, find the nearest chunks, drop weak matches.

        The similarity threshold is how the system can later say "not in the
        documents": if even the best passage scores below it, we return [].
        """
        k = top_k or self.top_k
        threshold = self.min_score if min_score is None else min_score
        hits = self.store.query(self.embedder.embed_query(question), k, doc_ids)
        results = [
            RetrievedChunk(
                chunk_id=h.chunk_id,
                text=h.text,
                doc_name=h.metadata["doc_name"],
                doc_id=h.metadata["doc_id"],
                page=h.metadata["page"],
                score=1.0 - h.distance,
            )
            for h in hits
        ]
        kept = [r for r in results if r.score >= threshold]
        logger.info("Retrieved %d/%d passages above threshold %.2f", len(kept), len(results), threshold)
        return kept
