"""Conversation history: what is kept for display and what is sent to the model."""

from __future__ import annotations

import re

MAX_TURN_CHARS = 1200  # long earlier answers would use up the per-minute token limit
_CITATION = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")


def recent_turns(history: list[dict], n: int) -> list[dict]:
    """The last `n` messages, shortened, as plain role/content pairs.

    Citation markers are removed because they number the passages of an earlier answer, not the current ones.
    """
    return [
        {"role": m["role"], "content": _CITATION.sub("", m["content"])[:MAX_TURN_CHARS]} for m in history[-n:]
    ]


def answered_turns(messages: list[dict]) -> list[dict]:
    """Question and answer pairs, leaving out questions that were stopped or failed before an answer existed."""
    turns: list[dict] = []
    for question, reply in zip(messages, messages[1:]):
        if question["role"] == "user" and reply["role"] == "assistant":
            turns += [{"role": m["role"], "content": m["content"]} for m in (question, reply)]
    return turns
