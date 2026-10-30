"""End-to-end answer evaluation with the real pipeline and a real LLM.

Usage: python evaluation/run_answers.py qwen3:4b
Writes evaluation/results/answers_<model>.jsonl (resumable: finished questions are skipped).
Uses the default shipped settings (chunk 800/150, top-k 4, min_score from Settings).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from common import RESULTS, build_index, load_questions  # noqa: E402

from voicerag.generation import Generator  # noqa: E402
from voicerag.pipeline import ask  # noqa: E402
from voicerag.retrieval import Retriever  # noqa: E402


def main(model: str) -> None:
    store, embedder, _ = build_index(800, 150, "c800")
    cfg_min = __import__("voicerag.config", fromlist=["Settings"]).Settings.from_env().min_score
    retriever = Retriever(embedder, store, top_k=4, min_score=cfg_min)
    generator = Generator(model)

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"answers_{model.replace(':', '_')}.jsonl"
    done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    questions = load_questions()
    print(f"{model}: {len(done)}/{len(questions)} already done, min_score={cfg_min}", flush=True)

    with out.open("a", encoding="utf-8") as f:
        for q in questions:
            if q.id in done:
                continue
            ans = ask(q.question, retriever, generator)
            rec = {
                "id": q.id, "category": q.category, "answerable": q.answerable, "question": q.question,
                "answer": ans.text, "grounded": ans.grounded, "latency_s": round(ans.latency_s, 2),
                "invalid_citations": ans.invalid_citations,
                "cited": [[p.doc_name, p.page, round(p.score, 3)] for p in ans.cited],
                "sources": [[p.doc_name, p.page, round(p.score, 3)] for p in ans.sources],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{q.id} grounded={ans.grounded} {ans.latency_s:5.1f}s  {ans.text[:70]!r}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "qwen3:4b")
