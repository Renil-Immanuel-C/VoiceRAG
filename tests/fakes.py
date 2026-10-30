"""Deterministic stand-in for Ollama so tests run offline and instantly."""

import hashlib
import math
import re

DIM = 128


def _vec(text: str) -> list[float]:
    """Hashed bag-of-words: texts sharing words get similar vectors."""
    v = [0.0] * DIM
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        h = int(hashlib.md5(word.encode()).hexdigest(), 16)
        v[h % DIM] += 1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


class FakeEmbedder:
    def __init__(self) -> None:
        self.document_calls = 0

    def embed_documents(self, texts):
        self.document_calls += 1
        return [_vec(t) for t in texts]

    def embed_query(self, text):
        return _vec(text)
