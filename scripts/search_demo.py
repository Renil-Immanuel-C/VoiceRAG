"""Index a PDF with real Ollama embeddings, then run semantic searches.

Usage: python scripts/search_demo.py docs/sample.pdf "your question" ["another question" ...]
"""

import sys
import time

from voicerag.config import Settings
from voicerag.embeddings import OllamaEmbedder
from voicerag.pipeline import index_pdf
from voicerag.retrieval import Retriever
from voicerag.vector_store import VectorStore


def main(pdf: str, questions: list[str]) -> None:
    cfg = Settings.from_env()
    embedder = OllamaEmbedder(cfg.embed_model, cfg.ollama_host)
    store = VectorStore(cfg.chroma_dir)

    t = time.perf_counter()
    result = index_pdf(pdf, cfg, embedder, store)
    state = "already indexed" if result.already_indexed else f"indexed {result.chunk_count} chunks"
    print(f"{result.doc_name}: {state} ({time.perf_counter() - t:.1f}s)")
    print(f"Store now holds {store.count()} chunks across {len(store.list_documents())} document(s)\n")

    retriever = Retriever(embedder, store, cfg.top_k, cfg.min_score)
    for q in questions:
        t = time.perf_counter()
        results = retriever.retrieve(q)
        print(f"Q: {q}  [{(time.perf_counter() - t) * 1000:.0f} ms]")
        for r in results:
            print(f"  {r.score:.3f}  {r.doc_name} p.{r.page}  {r.text[:110]!r}")
        print()


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
