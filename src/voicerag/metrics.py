"""Evaluation metrics. Pure functions, so the evaluator itself can be unit-tested.

A "ranked" list is [(doc_name, page), ...] best first (one entry per retrieved
chunk, so a page can appear more than once). `relevant` is a set of (doc_name, page).
"""

from __future__ import annotations

import math

Page = tuple[str, int]


def hit_at_k(ranked: list[Page], relevant: set[Page], k: int) -> float:
    """1.0 if any of the top-k chunks comes from a relevant page, else 0.0."""
    return 1.0 if any(p in relevant for p in ranked[:k]) else 0.0


def recall_at_k(ranked: list[Page], relevant: set[Page], k: int) -> float:
    """Fraction of the relevant pages that appear in the top-k chunks."""
    if not relevant:
        raise ValueError("recall is undefined without relevant pages")
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: list[Page], relevant: set[Page]) -> float:
    """1/rank of the first relevant chunk (0.0 if none was retrieved)."""
    for rank, page in enumerate(ranked, start=1):
        if page in relevant:
            return 1.0 / rank
    return 0.0


# Typographic characters some models write where a person would type plain ones.
_PLAIN = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u00a0": " ", "\u202f": " ", "\u00d7": "x"})


def keyword_correct(answer: str, groups: list[list[str]]) -> bool:
    """Crude correctness check: every group must have at least one alternative
    present (case-insensitive). Cheap and deterministic, but it can both miss
    correct paraphrases and accept answers that merely mention the words."""
    text = answer.translate(_PLAIN).replace(" %", "%").lower()
    return all(any(alt.lower() in text for alt in group) for group in groups)


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile (p in 0-100)."""
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")
