"""Safe handling of file names that come from the browser. Uploaded files are never saved."""

from __future__ import annotations

import re
from pathlib import Path

_UNSAFE = re.compile(r"[^\w. -]")


def safe_filename(name: str) -> str:
    """Strip directories and odd characters; never trust a client-supplied name."""
    base = Path(name.replace("\\", "/")).name  # drops ../ and C:\ prefixes
    base = _UNSAFE.sub("_", base).strip(" .")[-150:] or "document.pdf"
    return base if base.lower().endswith(".pdf") else base + ".pdf"
