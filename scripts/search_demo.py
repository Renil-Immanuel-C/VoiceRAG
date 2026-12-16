"""Index a PDF in memory and show which passages each question finds. No language-model calls.

Usage: python scripts/search_demo.py file.pdf "question 1" ["question 2" ...]
"""

import sys

from voicerag.config import Settings
from voicerag.embeddings import make_embedder
from voicerag.pipeline import index_pdf
from voicerag.retrieval import Retriever
from voicerag.vector_store import VectorStore


def main(pdf: str, questions: list[str]) -> None:
    cfg = Settings.from_env()
    embedder, store = make_embedder(cfg), VectorStore(cfg.embed_model)
    result = index_pdf(pdf, cfg, embedder, store)
    print(f"{result.doc_name}: {result.chunk_count} passages")
    retriever = Retriever(embedder, store, cfg.top_k, cfg.min_score)
    for q in questions:
        print(f"\nQ: {q}")
        found = retriever.retrieve(q)
        for p in found:
            print(f"  page {p.page:3d}  {p.match:8s} {p.score:.2f}  {p.text[:90]!r}")
        if not found:
            print("  nothing relevant found")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1], sys.argv[2:])
