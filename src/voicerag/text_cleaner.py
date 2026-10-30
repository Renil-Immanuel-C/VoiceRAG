"""Text cleaning: fix PDF extraction artefacts before chunking."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from voicerag.pdf_reader import PageText

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")  # "retriev-\nal" -> "retrieval"
_SOFT_NEWLINE = re.compile(r"(?<!\n)\n(?!\n)")  # single newline inside a paragraph
_SPACES = re.compile(r"[ \t]+")
_BLANK_RUNS = re.compile(r"\n{2,}")
_PAGE_NUMBER = re.compile(r"^(page\s+)?\d{1,4}(\s*(/|of)\s*\d{1,4})?$", re.IGNORECASE)


def clean_text(text: str) -> str:
    """Normalise one page of text. Paragraph breaks (blank lines) are kept."""
    # NFKC folds ligatures ("ﬁ" -> "fi") and odd spaces into plain characters.
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _SOFT_NEWLINE.sub(" ", text)
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _BLANK_RUNS.sub("\n\n", text)
    return text.strip()


def remove_repeated_lines(
    pages: list[PageText], min_pages: int = 4, ratio: float = 0.5, max_len: int = 80
) -> list[PageText]:
    """Drop running headers/footers and bare page numbers.

    A short line that appears on at least `ratio` of the pages is boilerplate,
    not content. Only documents with >= `min_pages` pages are filtered, because
    on tiny documents a repeated line may be real content.
    """
    filtered = [
        PageText(p.page, "\n".join(l for l in p.text.split("\n") if not _PAGE_NUMBER.match(l.strip())))
        for p in pages
    ]
    if len(pages) < min_pages:
        return filtered

    counts: Counter[str] = Counter()
    for p in filtered:
        counts.update({l.strip() for l in p.text.split("\n") if 0 < len(l.strip()) <= max_len})
    boiler = {line for line, n in counts.items() if n / len(pages) >= ratio}

    return [
        PageText(p.page, "\n".join(l for l in p.text.split("\n") if l.strip() not in boiler))
        for p in filtered
    ]


def clean_pages(pages: list[PageText]) -> list[PageText]:
    """Full cleaning pass: strip boilerplate lines, normalise, drop pages left empty."""
    result = []
    for p in remove_repeated_lines(pages):
        text = clean_text(p.text)
        if text:
            result.append(PageText(p.page, text))
    return result
