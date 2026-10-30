"""Ask questions (with follow-up memory) against the indexed documents.

Usage: python scripts/ask_demo.py "question 1" ["follow-up question" ...]
Questions are asked in order as one conversation. Run search_demo.py first to index.
Set VOICERAG_LLM_MODEL to compare models.
"""

import sys

from voicerag.config import Settings
from voicerag.embeddings import OllamaEmbedder
from voicerag.generation import Generator
from voicerag.pipeline import ask
from voicerag.retrieval import Retriever
from voicerag.vector_store import VectorStore


def main(questions: list[str]) -> None:
    cfg = Settings.from_env()
    store = VectorStore(cfg.chroma_dir)
    if store.count() == 0:
        sys.exit("Nothing indexed yet. Run scripts/search_demo.py first.")
    retriever = Retriever(OllamaEmbedder(cfg.embed_model, cfg.ollama_host), store, cfg.top_k)
    generator = Generator(cfg.llm_model, cfg.ollama_host)
    print(f"Model: {cfg.llm_model}\n")

    history: list[dict] = []
    for q in questions:
        ans = ask(q, retriever, generator, history)
        print(f"Q: {q}")
        if ans.standalone_question and ans.standalone_question != q:
            print(f"   (searched as: {ans.standalone_question})")
        print(f"A: {ans.text}")
        print(f"   grounded={ans.grounded}  latency={ans.latency_s:.1f}s  invalid_citations={ans.invalid_citations}")
        for s in ans.cited:
            print(f"   cited: {s.doc_name} p.{s.page} (score {s.score:.2f}): {s.text[:90]!r}")
        print()
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": ans.text}]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
