"""Print every question with both models' answers side by side, for manual review.

Usage: python evaluation/show_answers.py [id ...]
"""

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).parent
qs = {q["id"]: q for q in json.loads((ROOT / "dataset.json").read_text(encoding="utf-8"))["questions"]}
answers: dict = {}
for path in sorted((ROOT / "results").glob("answers_*.jsonl")):
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        answers.setdefault(r["id"], {})[path.stem.replace("answers_", "")] = r

wanted = sys.argv[1:] or list(qs)
for i in wanted:
    q = qs[i]
    print(f"\n## {i} [{q['category']}] {q['question']}  (relevant pages {q['relevant_pages']})")
    for model, r in answers.get(i, {}).items():
        print(f"  [{model}] grounded={r['grounded']} {r['latency_s']}s cited={[p for _, p, _ in r['cited']]} shown={[p for _, p, _ in r['sources']]}")
        print("     ", r["answer"].replace("\n", " ")[:450])
