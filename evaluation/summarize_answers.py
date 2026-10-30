"""Summarise answers_<model>.jsonl files into metrics tables.

Usage: python evaluation/summarize_answers.py
"""

import json
from collections import defaultdict
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).parent))

from common import RESULTS, load_questions  # noqa: E402

from voicerag.metrics import keyword_correct, mean, percentile  # noqa: E402


def pct(x: float) -> str:
    return f"{x:.0%}"


def summarize(path: Path, questions: dict) -> dict:
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    ans = [r for r in recs if r["answerable"]]
    unans = [r for r in recs if not r["answerable"]]

    def relevant(r):
        return set(questions[r["id"]].relevant)

    def retrieved_ok(r):  # was any relevant page among the passages shown to the LLM?
        return any((d, p) in relevant(r) for d, p, _ in r["sources"])

    def cited_ok(r):
        return any((d, p) in relevant(r) for d, p, _ in r["cited"])

    answered = [r for r in ans if r["grounded"]]
    llm_calls = [r for r in recs if r["sources"]]  # empty sources = gate/short-circuit, no LLM call
    out = {
        "n_total": len(recs), "n_answerable": len(ans), "n_unanswerable": len(unans),
        "answerable": {
            "answered": len(answered) / len(ans),
            "keyword_correct": mean([r["grounded"] and keyword_correct(r["answer"], questions[r["id"]].keywords) for r in ans]),
            "retrieval_had_evidence": mean([retrieved_ok(r) for r in ans]),
            "has_citation": mean([r["grounded"] and len(r["cited"]) > 0 for r in ans]),
            "citation_on_relevant_page": mean([r["grounded"] and cited_ok(r) for r in ans]),
            "wrong_refusals": [r["id"] for r in ans if not r["grounded"]],
            "keyword_misses": [r["id"] for r in ans if r["grounded"] and not keyword_correct(r["answer"], questions[r["id"]].keywords)],
            "no_relevant_citation": [r["id"] for r in answered if not cited_ok(r)],
        },
        "unanswerable": {
            "refused": mean([not r["grounded"] for r in unans]),
            "wrongly_answered": [r["id"] for r in unans if r["grounded"]],
        },
        "invalid_citation_events": sum(len(r["invalid_citations"]) for r in recs),
        "latency_all_p50": percentile([r["latency_s"] for r in recs], 50),
        "latency_all_p95": percentile([r["latency_s"] for r in recs], 95),
        "latency_llm_p50": percentile([r["latency_s"] for r in llm_calls], 50) if llm_calls else None,
        "latency_llm_p95": percentile([r["latency_s"] for r in llm_calls], 95) if llm_calls else None,
        "llm_calls": len(llm_calls),
    }
    by_cat = defaultdict(list)
    for r in recs:
        by_cat[r["category"]].append(r)
    out["by_category"] = {
        c: {"n": len(v), "grounded": mean([r["grounded"] for r in v]),
            "keyword_correct": mean([r["grounded"] and keyword_correct(r["answer"], questions[r["id"]].keywords) for r in v]) if v[0]["answerable"] else None}
        for c, v in by_cat.items()
    }
    return out


def main() -> None:
    questions = {q.id: q for q in load_questions()}
    for path in sorted(RESULTS.glob("answers_*.jsonl")):
        s = summarize(path, questions)
        a, u = s["answerable"], s["unanswerable"]
        print(f"\n=== {path.stem} ({s['n_total']} questions) ===")
        print(f"answerable (n={s['n_answerable']}): answered {pct(a['answered'])} | keyword-correct {pct(a['keyword_correct'])} "
              f"| retrieval had evidence {pct(a['retrieval_had_evidence'])}")
        print(f"   has citation {pct(a['has_citation'])} | citation on relevant page {pct(a['citation_on_relevant_page'])}")
        print(f"   wrong refusals: {a['wrong_refusals']}  keyword misses: {a['keyword_misses']}  no relevant citation: {a['no_relevant_citation']}")
        print(f"unanswerable (n={s['n_unanswerable']}): correctly refused {pct(u['refused'])}  wrongly answered: {u['wrongly_answered']}")
        print(f"invalid citations removed: {s['invalid_citation_events']}")
        print(f"latency all: p50 {s['latency_all_p50']:.1f}s p95 {s['latency_all_p95']:.1f}s | "
              f"LLM calls only (n={s['llm_calls']}): p50 {s['latency_llm_p50']:.1f}s p95 {s['latency_llm_p95']:.1f}s")
        for c, m in s["by_category"].items():
            kc = "-" if m["keyword_correct"] is None else pct(m["keyword_correct"])
            print(f"   {c:14s} n={m['n']:2d} grounded={pct(m['grounded'])} keyword-correct={kc}")
        (RESULTS / f"summary_{path.stem}.json").write_text(json.dumps(s, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
