"""Shared helpers for the evaluation scripts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import sample_report
from voicerag.config import Settings
from voicerag.embeddings import OllamaEmbedder
from voicerag.pipeline import index_pdf
from voicerag.vector_store import VectorStore

ROOT = Path(__file__).resolve().parents[1]
PDFS = [ROOT / "docs" / "sample.pdf", ROOT / "evaluation" / "fixtures" / "manual.pdf"]
RESULTS = ROOT / "evaluation" / "results"


@dataclass(frozen=True)
class Question:
    id: str
    category: str
    doc: str
    question: str
    relevant: frozenset  # {(doc_name, page), ...}
    answerable: bool
    keywords: list


def load_questions() -> list[Question]:
    raw = json.loads((ROOT / "evaluation" / "dataset.json").read_text(encoding="utf-8"))
    out = []
    for q in raw["questions"]:
        out.append(
            Question(
                id=q["id"],
                category=q["category"],
                doc=q["doc"],
                question=q["question"],
                relevant=frozenset((q["doc"], p) for p in q["relevant_pages"]),
                answerable=q.get("answerable", True),
                keywords=q.get("keywords", []),
            )
        )
    return out


def build_index(chunk_size: int, overlap: int, name: str) -> tuple[VectorStore, OllamaEmbedder, Settings]:
    """Index both evaluation PDFs into data/eval/<name> (kept out of your real store)."""
    sample_report.require()  # the public report is not in the repo; see evaluation/sample_report.py
    cfg = Settings(chunk_size=chunk_size, chunk_overlap=overlap, data_dir=ROOT / "data" / "eval" / name)
    embedder = OllamaEmbedder(cfg.embed_model, cfg.ollama_host)
    store = VectorStore(cfg.chroma_dir)
    for pdf in PDFS:
        index_pdf(pdf, cfg, embedder, store)  # skipped automatically if already indexed
    return store, embedder, cfg


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9@._-]+", text.lower())
