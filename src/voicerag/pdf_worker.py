"""Extracts PDF text in a separate process. Run by pdf_reader.py; do not import it in the app.

A hostile PDF can hang or crash the parser. Here that only ends this short-lived process, which has no API keys
in its environment, instead of the server every visitor shares. Reads the PDF from stdin, writes JSON to stdout.
"""

import json
import sys

import pymupdf

MAX_TEXT_CHARS = 5_000_000
MEMORY_LIMIT = 1024**3


def limit_resources(seconds: int) -> None:
    try:
        import resource  # Linux and macOS only; on Windows the parent's timeout still applies
    except ImportError:
        return
    resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT, MEMORY_LIMIT))
    except (ValueError, OSError):
        pass  # not supported on this platform


def extract(data: bytes, max_pages: int) -> dict:
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        if pdf.needs_pass:
            return {"error": "password"}
        if len(pdf) > max_pages:
            return {"error": "pages"}
        pages, total = [], 0
        for number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            total += len(text)
            if total > MAX_TEXT_CHARS:
                return {"error": "text"}
            if text:
                pages.append([number, text])
        return {"page_count": len(pdf), "pages": pages}


if __name__ == "__main__":
    limit_resources(int(sys.argv[2]))
    try:
        result = extract(sys.stdin.buffer.read(), int(sys.argv[1]))
    except Exception:
        result = {"error": "corrupt"}
    sys.stdout.buffer.write(json.dumps(result).encode("ascii"))
