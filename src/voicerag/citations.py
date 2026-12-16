"""Citation handling: make markers uniform and check them against the passages that were provided."""

from __future__ import annotations

import re

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_CJK_CITATION = re.compile(r"【(\d+(?:\s*,\s*\d+)*)(?:†[^】]*)?】")  # how gpt-oss models often cite


def normalize_citations(text: str) -> str:
    """Turn 【1】 and 【1†L3-L5】 into [1], the only form the rest of the app recognises."""
    return _CJK_CITATION.sub(r"[\1]", text)


def neutralize_reference_marks(text: str) -> str:
    """Rewrite a document's own "[12]" as "(ref 12)" so it can't be mistaken for one of our passage numbers."""
    return _CITATION.sub(r"(ref \1)", normalize_citations(text))


def verify_citations(text: str, n_sources: int) -> tuple[str, list[int], list[int]]:
    """Check every [n] in the answer against the passages actually provided.

    Returns (text with invalid numbers removed, valid numbers used, invalid numbers).
    This is what prevents fabricated citations from reaching the user.
    """
    valid: list[int] = []
    invalid: list[int] = []

    def fix(match: re.Match) -> str:
        nums = [int(n) for n in re.split(r"\s*,\s*", match.group(1))]
        good = [n for n in nums if 1 <= n <= n_sources]
        invalid.extend(n for n in nums if n not in good)
        valid.extend(n for n in good if n not in valid)
        return f"[{', '.join(map(str, good))}]" if good else ""

    return _CITATION.sub(fix, text).strip(), valid, invalid
