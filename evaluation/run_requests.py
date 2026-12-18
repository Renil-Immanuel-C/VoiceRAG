"""Does the app understand what is asked? Runs evaluation/requests.json through the app's own request handling.

Usage: python evaluation/run_requests.py
Needs the embedding service and the small rewriting model (see .env.example). The answer model is not called.
Writes evaluation/results/requests.json

The small model's replies are cached in data/eval/ (gitignored) by prompt, so a repeated run costs no quota.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from common import PDFS, RESULTS, ROOT  # noqa: E402

from voicerag.config import Settings  # noqa: E402
from voicerag.embeddings import make_embedder  # noqa: E402
from voicerag.generation import GenerationError  # noqa: E402
from voicerag.llm import make_generator  # noqa: E402
from voicerag.pipeline import gather, index_pdf  # noqa: E402
from voicerag.retrieval import Retriever  # noqa: E402
from voicerag.vector_store import VectorStore  # noqa: E402

PAUSE_S = 7  # Groq's free plan allows 10 requests a minute


class CachedModel:
    def __init__(self, model, path: Path) -> None:
        self.model, self.path, self.calls = model, path, 0
        self.replies = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def complete(self, messages: list[dict]) -> str:
        self.calls += 1
        key = hashlib.sha256(json.dumps([self.model.model, messages]).encode()).hexdigest()
        if key not in self.replies:
            time.sleep(PAUSE_S)
            try:
                self.replies[key] = self.model.complete(messages)
            except GenerationError as exc:  # the app would fall back to a plain search, which isn't what is measured here
                sys.exit(f"Stopped, nothing saved: {exc}")
            self.path.write_text(json.dumps(self.replies, indent=0), encoding="utf-8")
        return self.replies[key]


def turns(history: list[list[str]]) -> list[dict]:
    return [m for q, a in history for m in ({"role": "user", "content": q}, {"role": "assistant", "content": a})]


def is_right(q: dict, evidence) -> bool:
    """See the description in requests.json for what each kind of request expects."""
    found = {(p.doc_name, p.page) for p in evidence.passages}
    only = q.get("only")
    pages = {page for doc, page in found if not only or doc == only}
    wanted, stray = set(q["pages"]), any(only and doc != only for doc, _ in found)
    if q["expect"] == "list":
        return all(name in evidence.reply for name in q["docs"])
    if q["expect"] == "none":
        return not found
    if q["expect"] == "whole":
        return wanted <= pages and not stray
    if q["expect"] == "section":
        return bool(pages) and pages <= wanted
    return bool(pages & wanted)


def main() -> None:
    cfg = Settings.from_env()
    embedder, generator = make_embedder(cfg), make_generator(cfg)
    small = generator._rewriter = CachedModel(generator._rewriter, ROOT / "data" / "eval" / "request_replies.json")
    paths = {p.name: p for p in [*PDFS, ROOT / "evaluation" / "fixtures" / "letter.pdf"]}
    questions = json.loads((ROOT / "evaluation" / "requests.json").read_text(encoding="utf-8"))["questions"]

    stores: dict[tuple, VectorStore] = {}  # one per set of documents, like the app's chats
    rows = []
    for q in questions:
        docs = tuple(q["docs"])
        if docs not in stores:
            stores[docs] = VectorStore(cfg.embed_model)
            for name in docs:
                index_pdf(paths[name], cfg, embedder, stores[docs])
        before = small.calls
        retriever = Retriever(embedder, stores[docs], cfg.top_k, cfg.min_score)
        *_, (_, evidence) = gather(q["question"], retriever, generator, turns(q.get("history", [])), None)
        row = {
            "id": q["id"], "group": q["group"], "expect": q["expect"], "question": q["question"],
            "right": is_right(q, evidence), "small_model_calls": small.calls - before, "searched_for": evidence.question,
            "passages": [[p.doc_name, p.page, round(p.score, 3), p.match] for p in evidence.passages],
        }
        rows.append(row)
        print("ok  " if row["right"] else "FAIL", q["id"], q["question"], "" if row["right"] else f"-> {evidence.question} {row['passages']} {evidence.reply}")

    report = {"right": sum(r["right"] for r in rows), "of": len(rows), "by_kind": {}, "by_group": {}}
    for field, key in (("by_kind", "expect"), ("by_group", "group")):
        for value in dict.fromkeys(r[key] for r in rows):
            group = [r["right"] for r in rows if r[key] == value]
            report[field][value] = [sum(group), len(group)]
    report["needed_small_model"] = sum(bool(r["small_model_calls"]) for r in rows)
    print(json.dumps(report, indent=1))
    (RESULTS / "requests.json").write_text(json.dumps({**report, "questions": rows}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
