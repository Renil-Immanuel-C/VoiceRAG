"""Retrieval evaluation: Recall@K, MRR, chunk-size comparison, threshold analysis, hybrid search.

Usage: python evaluation/run_retrieval.py
Needs Ollama running with nomic-embed-text. No LLM calls. Writes evaluation/results/retrieval.json
"""

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from common import RESULTS, build_index, load_questions, tokenize  # noqa: E402

from voicerag.metrics import hit_at_k, mean, recall_at_k, reciprocal_rank  # noqa: E402

CONFIGS = [(400, 80), (800, 150), (1200, 200)]
KS = (1, 3, 5, 10)
POOL = 30  # candidates taken from each retriever before fusing


class BM25:
    """Minimal Okapi BM25 over chunk texts (k1=1.5, b=0.75)."""

    def __init__(self, hits, k1=1.5, b=0.75):
        self.hits, self.k1, self.b = hits, k1, b
        self.docs = [Counter(tokenize(h.text)) for h in hits]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def rank(self, query: str, n: int):
        q = tokenize(query)
        scores = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in q:
                if t in d:
                    tf = d[t]
                    s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            scores.append((s, i))
        scores.sort(reverse=True)
        return [self.hits[i] for s, i in scores[:n] if s > 0]


def rrf(rankings, k=60):
    """Reciprocal Rank Fusion: score(chunk) = sum over rankers of 1/(k + rank)."""
    score, obj = defaultdict(float), {}
    for ranking in rankings:
        for r, h in enumerate(ranking, start=1):
            score[h.chunk_id] += 1 / (k + r)
            obj[h.chunk_id] = h
    return [obj[c] for c in sorted(score, key=score.get, reverse=True)]


def page(h):
    return (h.metadata["doc_name"], h.metadata["page"])


def evaluate(ranked_by_q, questions):
    ans = [q for q in questions if q.answerable]
    out = {"n": len(ans)}
    for k in KS:
        out[f"hit@{k}"] = mean([hit_at_k([page(h) for h in ranked_by_q[q.id]], set(q.relevant), k) for q in ans])
        out[f"recall@{k}"] = mean([recall_at_k([page(h) for h in ranked_by_q[q.id]], set(q.relevant), k) for q in ans])
    out["mrr"] = mean([reciprocal_rank([page(h) for h in ranked_by_q[q.id]], set(q.relevant)) for q in ans])
    return out


def fmt(m):
    return "  ".join(f"{k}={m[k]:.2f}" for k in m if k != "n")


def main() -> None:
    questions = load_questions()
    results = {}
    for size, overlap in CONFIGS:
        name = f"c{size}"
        store, embedder, _ = build_index(size, overlap, name)
        chunks = store.all_chunks()
        bm25 = BM25(chunks)
        dense, sparse, hybrid, top1 = {}, {}, {}, {}
        for q in questions:
            hits = store.query(embedder.embed_query(q.question), POOL)
            dense[q.id] = hits
            top1[q.id] = 1 - hits[0].distance
            sparse[q.id] = bm25.rank(q.question, POOL)
            hybrid[q.id] = rrf([hits, sparse[q.id]])

        r = {"chunks": len(chunks), "dense": evaluate(dense, questions),
             "bm25": evaluate(sparse, questions), "hybrid": evaluate(hybrid, questions)}
        cat = defaultdict(list)
        for q in questions:
            if q.answerable:
                cat[q.category].append(q)
        r["dense_by_category"] = {c: evaluate(dense, qs) for c, qs in cat.items()}
        r["top1_scores"] = {q.id: round(top1[q.id], 4) for q in questions}
        r["misses_hit@5"] = {
            "dense": [q.id for q in questions if q.answerable and hit_at_k([page(h) for h in dense[q.id]], set(q.relevant), 5) == 0],
            "hybrid": [q.id for q in questions if q.answerable and hit_at_k([page(h) for h in hybrid[q.id]], set(q.relevant), 5) == 0],
        }
        r["_dense_ranked"] = {q.id: [(page(h), round(1 - h.distance, 3)) for h in dense[q.id][:5]] for q in questions}
        results[f"{size}/{overlap}"] = r

        print(f"\n=== chunk size {size}, overlap {overlap}: {len(chunks)} chunks ===")
        for m in ("dense", "bm25", "hybrid"):
            print(f"  {m:7s} {fmt(r[m])}")
        print(f"  dense misses at hit@5: {r['misses_hit@5']['dense']}   hybrid misses: {r['misses_hit@5']['hybrid']}")

    # ---- per-category detail and threshold analysis on the default configuration
    r = results["800/150"]
    print("\n=== default config (800/150), dense retrieval by category ===")
    for c, m in r["dense_by_category"].items():
        print(f"  {c:14s} n={m['n']:2d} {fmt(m)}")

    groups = defaultdict(list)
    for q in questions:
        label = "answerable" if q.answerable else ("insufficient" if q.category in ("insufficient", "multi_doc") else q.category)
        groups[label].append(r["top1_scores"][q.id])
    print("\n=== top-1 similarity score by question type (800/150) ===")
    for g, v in groups.items():
        print(f"  {g:11s} n={len(v):2d} min={min(v):.3f} median={sorted(v)[len(v)//2]:.3f} max={max(v):.3f}")

    print("\n=== similarity-threshold gate on the top-1 score ===")
    print("  threshold  answerable_kept  insufficient_rejected  unrelated_rejected")
    thr_rows = []
    for t in (0.55, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70, 0.72):
        kept = mean([s >= t for s in groups["answerable"]])
        ins = mean([s < t for s in groups["insufficient"]])
        unr = mean([s < t for s in groups["unrelated"]])
        thr_rows.append({"t": t, "answerable_kept": kept, "insufficient_rejected": ins, "unrelated_rejected": unr})
        print(f"  {t:9.2f}  {kept:15.2f}  {ins:21.2f}  {unr:18.2f}")
    r["threshold_table"] = thr_rows

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "retrieval.json").write_text(json.dumps(results, indent=2, default=list), encoding="utf-8")
    print(f"\nSaved {RESULTS / 'retrieval.json'}")


if __name__ == "__main__":
    main()
