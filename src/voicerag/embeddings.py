"""Text -> vector, using an embedding model served by Ollama."""

from __future__ import annotations

import logging
from typing import Protocol

import ollama

logger = logging.getLogger(__name__)

# nomic-embed-text was trained with task prefixes. Documents and queries get
# different ones so a short question lands near the passages that answer it.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


class EmbeddingError(Exception):
    """Embedding failed (Ollama not running, model missing, bad response)."""


class Embedder(Protocol):
    """Anything that can embed documents and queries (real client or test fake)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class OllamaEmbedder:
    def __init__(
        self,
        model: str = "nomic-embed-text",
        host: str = "http://localhost:11434",
        batch_size: int = 16,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self._client = ollama.Client(host=host)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        try:
            response = self._client.embed(model=self.model, input=texts)
        except ollama.ResponseError as exc:
            raise EmbeddingError(
                f"Ollama rejected the request for model '{self.model}': {exc.error}. "
                f"Is it pulled? Try: ollama pull {self.model}"
            ) from exc
        except Exception as exc:  # connection refused, timeouts, ...
            raise EmbeddingError(f"Cannot reach Ollama for embeddings: {exc}") from exc

        vectors = [list(v) for v in response.embeddings]
        if len(vectors) != len(texts):
            raise EmbeddingError(f"Expected {len(texts)} vectors, got {len(vectors)}")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed passages in batches (one HTTP call per batch, not per chunk)."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [DOC_PREFIX + t for t in texts[start : start + self.batch_size]]
            vectors.extend(self._embed(batch))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise EmbeddingError("Cannot embed an empty query")
        return self._embed([QUERY_PREFIX + text.strip()])[0]
