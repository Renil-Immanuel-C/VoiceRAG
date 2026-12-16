"""Text -> vector, using a hosted embedding model."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Protocol

from voicerag.config import Settings
from voicerag.providers import PROVIDER_ERRORS, explain_error, make_client


class EmbeddingError(Exception):
    """Embedding failed (service unavailable, limit reached, bad response)."""


class Embedder(Protocol):
    """Anything that can embed documents and queries (real client or test fake)."""

    model: str

    def embed_documents(
        self, texts: list[str], on_progress: Callable[[int, int], None] | None = None
    ) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class ApiEmbedder:
    """OpenAI-compatible /embeddings endpoint.

    bge-m3 uses the same plain text for passages and questions, so there are no task prefixes.
    """

    def __init__(self, model: str, client, batch_size: int = 32) -> None:
        self.model = model
        self.batch_size = batch_size
        self._client = client

    def _embed(self, texts: list[str]) -> list[list[float]]:
        try:
            # "float" is explicit because the SDK otherwise asks for base64, which not every provider supports.
            response = self._client.embeddings.create(model=self.model, input=texts, encoding_format="float")
        except PROVIDER_ERRORS as exc:
            raise EmbeddingError(explain_error(exc, "embedding", self.model)) from exc

        vectors = [list(item.embedding) for item in sorted(response.data or [], key=lambda d: d.index)]
        valid = (
            len(vectors) == len(texts)
            and len({len(v) for v in vectors}) == 1
            and all(math.isfinite(x) for v in vectors for x in v)
            and all(any(v) for v in vectors)
        )
        if not valid:
            raise EmbeddingError("The embedding service returned an unusable response. Please try again.")
        return vectors

    def embed_documents(
        self, texts: list[str], on_progress: Callable[[int, int], None] | None = None
    ) -> list[list[float]]:
        """Embed passages in batches. Identical passages are sent once. Progress is (done, total)."""
        unique = list(dict.fromkeys(texts))
        vectors: dict[str, list[float]] = {}
        for start in range(0, len(unique), self.batch_size):
            batch = unique[start : start + self.batch_size]
            vectors.update(zip(batch, self._embed(batch)))
            if on_progress:
                on_progress(len(vectors), len(unique))
        return [vectors[t] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise EmbeddingError("Cannot embed an empty query")
        return self._embed([text.strip()])[0]


def make_embedder(settings: Settings) -> ApiEmbedder:
    if not (settings.embed_base_url and settings.embed_api_key):
        raise EmbeddingError("The embedding service isn't configured (see .env.example).")
    return ApiEmbedder(settings.embed_model, make_client(settings.embed_base_url, settings.embed_api_key))
