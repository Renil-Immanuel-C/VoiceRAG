"""Retrieval evaluation, using the same Retriever as the app.

Usage: python evaluation/run_retrieval.py
Needs the embedding service (see .env.example). No language-model calls.
Writes evaluation/results/retrieval_<embedding model>.json

Compares plain semantic search with the app's retrieval, and shows what each similarity threshold would keep.
Follow-up questions are searched in their written-out form, so this measures search and not rewriting.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from common import RESULTS, build_index, load_questions, slug  # noqa: E402

from voicerag.metrics import hit_at_k, mean, recall_at_k, reciprocal_rank  # noqa: E402
from voicerag.retrieval import Retriever, is_overview_question  # noqa: E402


def pages(passages):
    return [(p["doc"], p["page"]) for p in passages]


def summary(rows: list[dict], key: str, relevant: dict) -> dict:
    """Ranking quality on answerable questions, over the passages the model would be shown."""
    return {
        "n": len(rows),
        "found": mean([hit_at_k(pages(r[key]), relevant[r["id"]], 99) for r in rows]),
        "hit@1": mean([hit_at_k(pages(r[key]), relevant[r["id"]], 1) for r in rows]),
        "recall": mean([recall_at_k(pages(r[key]), relevant[r["id"]], 99) for r in rows]),
        "mrr": mean([reciprocal_rank(pages(r[key]), relevant[r["id"]]) for r in rows]),
    }


def main() -> None:
    store, embedder, cfg, doc_ids = build_index()
    questions = load_questions()
    retriever = Retriever(embedder, store, cfg.top_k, cfg.min_score)
    relevant = {q.id: set(q.relevant) for q in questions}

    rows = []
    for q in questions:
        scope = [doc_ids[q.scope]] if q.scope else None
        hits = store.query(embedder.embed_query(q.standalone), cfg.top_k, scope)
        semantic = [{"doc": h.metadata["doc_name"], "page": h.metadata["page"], "score": round(1 - h.distance, 3)} for h in hits]
        found = [
            {"doc": c.doc_name, "page": c.page, "score": round(c.score, 3), "match": c.match}
            for c in retriever.retrieve(q.standalone, doc_ids=scope)
        ]
        rows.append({"id": q.id, "category": q.category, "answerable": q.answerable, "question": q.standalone,
                     "overview": is_overview_question(q.standalone), "top_score": semantic[0]["score"],
                     "semantic_gated": [s for s in semantic if s["score"] >= cfg.min_score], "app": found})

    answerable = [r for r in rows if r["answerable"]]
    categories = list(dict.fromkeys(r["category"] for r in answerable))
    report = {
        "embed_model": cfg.embed_model, "chunks": store.count(), "top_k": cfg.top_k, "min_score": cfg.min_score,
        "semantic": summary(answerable, "semantic_gated", relevant),
        "app": summary(answerable, "app", relevant),
        "app_by_category": {c: summary([r for r in answerable if r["category"] == c], "app", relevant) for c in categories},
        "nothing_found": [r["id"] for r in answerable if not r["app"]],
        "wrong_pages_only": [r["id"] for r in answerable if r["app"] and not hit_at_k(pages(r["app"]), relevant[r["id"]], 99)],
        "unrelated_with_passages": [r["id"] for r in rows if r["category"] == "unrelated" and r["app"]],
    }

    print(f"{cfg.embed_model}: {store.count()} passages, top-{cfg.top_k}, threshold {cfg.min_score}\n")
    for name in ("semantic", "app"):
        print(f"{name:9s}", "  ".join(f"{k}={v:.2f}" if k != "n" else f"n={v}" for k, v in report[name].items()))
    for c, m in report["app_by_category"].items():
        print(f"   {c:14s}", "  ".join(f"{k}={v:.2f}" if k != "n" else f"n={v}" for k, v in m.items()))
    for key in ("nothing_found", "wrong_pages_only", "unrelated_with_passages"):
        print(f"{key}: {report[key]}")

    # Overview questions never use the threshold, so they are left out of its calibration.
    groups: dict[str, list[float]] = {"answerable": [], "insufficient": [], "unrelated": []}
    for r in rows:
        if not r["overview"]:
            groups["answerable" if r["answerable"] else "unrelated" if r["category"] == "unrelated" else "insufficient"].append(r["top_score"])
    print("\nBest similarity per question")
    for g, v in groups.items():
        print(f"   {g:12s} n={len(v):2d}  min={min(v):.3f}  median={sorted(v)[len(v) // 2]:.3f}  max={max(v):.3f}")
    print("\nthreshold  answerable kept  unrelated rejected")
    report["thresholds"] = []
    for t in [x / 100 for x in range(40, 66, 2)]:
        kept, rejected = mean([s >= t for s in groups["answerable"]]), mean([s < t for s in groups["unrelated"]])
        report["thresholds"].append({"threshold": t, "answerable_kept": kept, "unrelated_rejected": rejected})
        print(f"   {t:.2f}       {kept:5.0%}            {rejected:5.0%}")

    report["scores"] = groups
    report["questions"] = rows
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"retrieval_{slug(cfg.embed_model)}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
