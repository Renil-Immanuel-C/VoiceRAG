"""Shared helpers for the evaluation scripts."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import sample_report
from voicerag.config import Settings
from voicerag.embeddings import ApiEmbedder, make_embedder
from voicerag.pipeline import index_pdf
from voicerag.vector_store import VectorStore

ROOT = Path(__file__).resolve().parents[1]
PDFS = [ROOT / "docs" / "sample.pdf", ROOT / "evaluation" / "fixtures" / "manual.pdf"]
RESULTS = ROOT / "evaluation" / "results"


@dataclass(frozen=True)
class Question:
    id: str
    category: str
    question: str
    relevant: frozenset  # {(doc_name, page), ...}
    answerable: bool
    keywords: list
    standalone: str  # the question as it should read without the conversation
    scope: str = ""  # search only this document, as if selected under "Search in"
    history: list = field(default_factory=list)  # earlier turns, for follow-up questions


def load_questions() -> list[Question]:
    raw = json.loads((ROOT / "evaluation" / "dataset.json").read_text(encoding="utf-8"))
    return [
        Question(
            id=q["id"],
            category=q["category"],
            question=q["question"],
            relevant=frozenset((q["doc"], p) for p in q["relevant_pages"]),
            answerable=q.get("answerable", True),
            keywords=q.get("keywords", []),
            standalone=q.get("standalone", q["question"]),
            scope=q.get("scope", ""),
            history=q.get("history", []),
        )
        for q in raw["questions"]
    ]


def slug(model: str) -> str:
    """File-name-safe model name."""
    return model.strip("@").replace("/", "_").replace(":", "_")


def build_index() -> tuple[VectorStore, ApiEmbedder, Settings, dict[str, str]]:
    """Index both evaluation PDFs with the configured embedding model. Also returns {file name: document id}.

    The index is kept in data/eval/ (gitignored) so repeated runs don't spend the embedding quota again.
    """
    sample_report.require()  # the public report is not in the repo; see evaluation/sample_report.py
    cfg = replace(Settings.from_env(), chunk_size=800, chunk_overlap=150)
    embedder = make_embedder(cfg)
    store = VectorStore(cfg.embed_model, ROOT / "data" / "eval" / slug(cfg.embed_model), name="evaluation")
    for pdf in PDFS:
        index_pdf(pdf, cfg, embedder, store)  # skipped automatically if already indexed
    return store, embedder, cfg, {d.doc_name: d.doc_id for d in store.list_documents()}
