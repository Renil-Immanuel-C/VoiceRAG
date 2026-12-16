"""Index a PDF in memory and ask questions about it as one conversation.

Usage: python scripts/ask_demo.py file.pdf "question 1" ["follow-up question" ...]
"""

import sys

from voicerag.config import Settings
from voicerag.embeddings import make_embedder
from voicerag.llm import make_generator
from voicerag.pipeline import ask, index_pdf
from voicerag.retrieval import Retriever
from voicerag.vector_store import VectorStore


def main(pdf: str, questions: list[str]) -> None:
    cfg = Settings.from_env()
    embedder, store = make_embedder(cfg), VectorStore(cfg.embed_model)
    index_pdf(pdf, cfg, embedder, store)
    retriever = Retriever(embedder, store, cfg.top_k, cfg.min_score)
    generator = make_generator(cfg)
    print(f"Model: {cfg.llm_model}\n")

    history: list[dict] = []
    for q in questions:
        ans = ask(q, retriever, generator, history)
        print(f"Q: {q}")
        if ans.standalone_question:
            print(f"   (searched as: {ans.standalone_question})")
        print(f"A: {ans.text}")
        print(f"   grounded={ans.grounded}  latency={ans.latency_s:.1f}s  invalid_citations={ans.invalid_citations}")
        for s in ans.cited:
            print(f"   cited: {s.doc_name} p.{s.page} ({s.match}): {s.text[:90]!r}")
        print()
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": ans.text}]


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1], sys.argv[2:])
