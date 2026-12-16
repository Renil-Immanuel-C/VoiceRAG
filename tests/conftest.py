import os

import pymupdf
import pytest

from voicerag import config


@pytest.fixture(autouse=True)
def no_real_credentials(tmp_path, monkeypatch):
    """Keep tests offline: ignore the developer's .env file, keys and settings."""
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "no.env")
    for name in list(os.environ):
        if name.startswith(("VOICERAG_", "GROQ_", "CLOUDFLARE_")):
            monkeypatch.delenv(name)


@pytest.fixture
def make_pdf(tmp_path):
    """Factory: make_pdf("a.pdf", ["page 1 text", "page 2 text"]) -> Path."""

    def _make(name: str, page_texts: list[str]):
        doc = pymupdf.open()
        for text in page_texts:
            page = doc.new_page()
            if text:
                page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), text, fontsize=11)
        path = tmp_path / name
        doc.save(path)
        doc.close()
        return path

    return _make
