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


_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_BOLD_LINE = re.compile(r"^\*\*([^*\n]+?):?\*\*:?[ \t]*(?=\n)", re.MULTILINE)  # a line of bold text with more text below it


def answer_markdown(text: str) -> str:
    """Model answers keep their Markdown (lists, bold), but a stray $ must not start LaTeX.

    Links and images are switched off by breaking their syntax. A PDF can contain hidden instructions, and an image
    the model was tricked into writing would make the browser send data to its address without a click.
    Citation markers like [1] are shown as small badges. Display only: the stored answer text is unchanged.
    """
    text = _BOLD_LINE.sub(r"### \1", text)  # the model often writes its headings this way
    text = text.replace("](", "] (").replace("]:", r"]\:").replace("$", r"\$")
    return _CITATION.sub(r":blue-badge[\1]", text)


def match_color(score: float) -> str:
    """Streamlit text colour name that goes with match_strength (green / violet / orange)."""
    return "green" if score >= 0.62 else "violet" if score >= 0.54 else "orange"


def match_strength(score: float) -> str:
    """Plain-language reading of a cosine similarity. Bands follow the calibration in docs/EVALUATION.md
    (with bge-m3, unrelated questions scored below 0.50 and the typical answerable one 0.65)."""
    if score >= 0.62:
        return "Strong match"
    if score >= 0.54:
        return "Good match"
    return "Weak match"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"
