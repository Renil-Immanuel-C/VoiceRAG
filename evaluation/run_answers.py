"""End-to-end answer evaluation with the real pipeline and a real language model.

Usage: python evaluation/run_answers.py [model] [seconds between questions]
Writes evaluation/results/answers_<model>.jsonl (resumable: finished questions are skipped).
Uses the app's default settings. Groq's free plan allows 100 requests a day and 8,000 tokens a minute per model,
so the default pause is 20 seconds and a full run uses about half of one day's allowance.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from common import RESULTS, build_index, load_questions, slug  # noqa: E402

from voicerag.llm import make_generator  # noqa: E402
from voicerag.pipeline import ask  # noqa: E402
from voicerag.retrieval import Retriever  # noqa: E402


def main(model: str | None, pause: float) -> None:
    store, embedder, cfg, doc_ids = build_index()
    model = model or cfg.llm_model
    retriever = Retriever(embedder, store, cfg.top_k, cfg.min_score)
    generator = make_generator(cfg, model)

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"answers_{slug(model)}.jsonl"
    done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    questions = [q for q in load_questions() if q.id not in done]
    print(f"{model}: {len(done)} done, {len(questions)} to go", flush=True)

    with out.open("a", encoding="utf-8") as f:
        for q in questions:
            ans = ask(q.question, retriever, generator, q.history, [doc_ids[q.scope]] if q.scope else None)
            rec = {
                "id": q.id, "category": q.category, "answerable": q.answerable, "question": q.question,
                "searched_for": ans.standalone_question, "answer": ans.text, "grounded": ans.grounded,
                "refused": ans.refused, "latency_s": round(ans.latency_s, 2), "invalid_citations": ans.invalid_citations,
                "cited": [[p.doc_name, p.page, round(p.score, 3)] for p in ans.cited],
                "sources": [[p.doc_name, p.page, round(p.score, 3)] for p in ans.sources],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{q.id} grounded={ans.grounded} refused={ans.refused} {ans.latency_s:4.1f}s  {ans.text[:70]!r}", flush=True)
            if ans.sources:  # no passages means the model wasn't called
                time.sleep(pause)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1] if len(sys.argv) > 1 else None, float(sys.argv[2]) if len(sys.argv) > 2 else 20)
