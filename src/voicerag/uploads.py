"""Safe handling of files uploaded through the web UI."""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

_UNSAFE = re.compile(r"[^A-Za-z0-9._ -]")


def safe_filename(name: str) -> str:
    """Strip directories and odd characters; never trust a client-supplied name."""
    base = Path(name.replace("\\", "/")).name  # drops ../ and C:\ prefixes
    base = _UNSAFE.sub("_", base).strip(" .") or "document.pdf"
    return base if base.lower().endswith(".pdf") else base + ".pdf"


def save_upload(name: str, data: bytes, upload_dir: Path) -> Path:
    """Store bytes under data/uploads/<hash8>/<safe name>.

    The hash folder means two different files with the same name never overwrite
    each other, while the file name itself stays clean for display and citation.
    """
    folder = upload_dir / hashlib.sha256(data).hexdigest()[:8]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / safe_filename(name)
    path.write_bytes(data)
    return path


def delete_upload(doc_hash: str, upload_dir: Path) -> None:
    """Remove the stored copy of a document (folder name = first 8 hash chars)."""
    folder = upload_dir / doc_hash[:8]
    if folder.is_dir() and folder.resolve().parent == upload_dir.resolve():
        shutil.rmtree(folder, ignore_errors=True)
