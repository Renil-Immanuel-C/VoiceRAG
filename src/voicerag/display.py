"""Small text helpers for showing untrusted text (file names, PDF passages) safely in the UI."""

from __future__ import annotations

import re
from pathlib import PurePath

# Characters that Streamlit's Markdown would interpret: emphasis, code, headings,
# links, HTML, tables, strikethrough, and $ (which starts LaTeX math).
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]<>#~|$])")


def shorten_middle(name: str, limit: int = 30) -> str:
    """Shorten a long file name while keeping its start and extension.

    "a_very_long_report_name_2024_final_v3.pdf" -> "a_very_long_repo…_final_v3.pdf"
    """
    if len(name) <= limit:
        return name
    suffix = PurePath(name).suffix
    stem = name[: len(name) - len(suffix)] if suffix else name
    keep = max(limit - len(suffix) - 1, 4)  # room left for the stem plus the ellipsis
    head = (keep + 1) // 2
    tail = keep - head
    return f"{stem[:head]}…{stem[len(stem) - tail:] if tail else ''}{suffix}"


def escape_markdown(text: str) -> str:
    """Show text literally: PDF passages and user input are data, not formatting."""
    return _MD_SPECIAL.sub(r"\\\1", text)


_CITATION = re.compile(r"\[(\d+)\](?!\()")  # [1], but not a Markdown link like [1](url)


def answer_markdown(text: str) -> str:
    """Model answers keep their Markdown (lists, bold), but a stray $ must not start LaTeX.

    Citation markers like [1] are shown as small badges. Display only: the stored answer text is unchanged.
    """
    return _CITATION.sub(r":blue-badge[\1]", text.replace("$", r"\$"))


def match_color(score: float) -> str:
    """Streamlit text colour name that goes with match_strength (green / violet / orange)."""
    return "green" if score >= 0.70 else "violet" if score >= 0.60 else "orange"


def match_strength(score: float) -> str:
    """Plain-language reading of a cosine similarity. Bands follow the calibration in docs/EVALUATION.md
    (off-topic questions scored <= 0.57, answerable ones >= 0.62, typical relevant 0.70-0.74)."""
    if score >= 0.70:
        return "Strong match"
    if score >= 0.60:
        return "Good match"
    return "Weak match"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"
