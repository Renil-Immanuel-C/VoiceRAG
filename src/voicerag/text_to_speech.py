"""Prepares answers to be read aloud. The browser does the speaking (see ui/speech.js)."""

from __future__ import annotations

import re

_CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
_LIST_MARK = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+", re.MULTILINE)
_MARKDOWN = re.compile(r"[*_`#>|~]+")
_SENTENCE_END = re.compile(r"(?<=[.!?:;])\s+")

MAX_PART_CHARS = 200  # some browsers go silent partway through longer utterances


def prepare_for_speech(text: str) -> str:
    """Remove things that sound wrong aloud: [1] markers, list marks and markdown symbols."""
    text = _CITATION.sub("", text)
    text = _LIST_MARK.sub("", text)
    text = re.sub(r"(?<=[^\s.!?:;,])\s*\n+", ". ", text)  # a line end without punctuation still needs a pause
    text = _MARKDOWN.sub("", text)
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\s+([.,;:!?])", r"\1", text).strip()  # "examples ." left by a removed [1]


def speech_parts(text: str) -> list[str]:
    """Split an answer into pieces to speak one after another.

    Pieces end at a sentence where possible. Short sentences share a piece, because browsers pause for
    almost a second between pieces.
    """
    parts: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(prepare_for_speech(text)):
        if current and len(current) + 1 + len(sentence) > MAX_PART_CHARS:
            parts.append(current)
            current = ""
        for word in sentence.split():
            if current and len(current) + 1 + len(word) > MAX_PART_CHARS:
                parts.append(current)
                current = word
            else:
                current = f"{current} {word}".strip()
    parts.append(current)
    return [p for p in parts if any(c.isalnum() for c in p)]
