"""Run read -> clean -> chunk on a PDF and print statistics (no embeddings yet).

Usage: python scripts/ingest_preview.py docs/sample.pdf
"""

import statistics
import sys

from voicerag.chunking import chunk_pages
from voicerag.config import Settings
from voicerag.pdf_reader import PDFReadError, read_pdf
from voicerag.text_cleaner import clean_pages


def main(path: str) -> int:
    cfg = Settings.from_env()
    try:
        doc = read_pdf(path, cfg.max_pdf_mb)
    except PDFReadError as exc:
        print(f"ERROR: {exc}")
        return 1

    pages = clean_pages(doc.pages)
    chunks = chunk_pages(pages, doc.doc_hash, doc.name, cfg.chunk_size, cfg.chunk_overlap)
    sizes = [len(c.text) for c in chunks]

    print(f"Document      : {doc.name} (hash {doc.doc_hash[:12]})")
    print(f"Pages         : {doc.page_count} total, {len(pages)} with text after cleaning")
    print(f"Chunks        : {len(chunks)} (size={cfg.chunk_size}, overlap={cfg.chunk_overlap})")
    print(f"Chunk length  : min {min(sizes)}, median {int(statistics.median(sizes))}, max {max(sizes)}")
    for c in chunks[:3]:
        print(f"\n--- {c.chunk_id} | page {c.page} ---\n{c.text[:300]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "docs/sample.pdf"))
