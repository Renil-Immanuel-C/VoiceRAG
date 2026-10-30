
import json
from pathlib import Path

import fitz  # PyMuPDF


PDF_PATH = Path("docs/sample.pdf")
OUTPUT_PATH = Path("chunks.json")

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def extract_pages(pdf_path):
    """Extract text from a PDF, keeping track of page numbers."""
    pages = []

    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if text:
                pages.append({
                    "page": page_number,
                    "text": text
                })

    return pages


def split_into_chunks(pages):
    """Split page text into overlapping chunks."""
    chunks = []
    chunk_id = 0

    for page in pages:
        text = page["text"]
        start = 0

        while start < len(text):
            end = min(start + CHUNK_SIZE, len(text))
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "chunk_id": chunk_id,
                    "page": page["page"],
                    "text": chunk_text
                })
                chunk_id += 1

            if end == len(text):
                break

            start = end - CHUNK_OVERLAP

    return chunks


def main():
    if not PDF_PATH.exists():
        print(f"PDF not found: {PDF_PATH}")
        print("Place your PDF at docs/sample.pdf")
        return

    pages = extract_pages(PDF_PATH)
    chunks = split_into_chunks(pages)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)

    print(f"Pages containing text: {len(pages)}")
    print(f"Chunks created: {len(chunks)}")
    print(f"Saved chunks to: {OUTPUT_PATH}")

    for chunk in chunks[:3]:
        print(f"\n--- Chunk {chunk['chunk_id']} | Page {chunk['page']} ---")
        print(chunk["text"][:250])


if __name__ == "__main__":
    main()
