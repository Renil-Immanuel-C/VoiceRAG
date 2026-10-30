import uuid

import pytest

from fakes import FakeEmbedder
from voicerag.config import Settings
from voicerag.pdf_reader import NoExtractableTextError
from voicerag.pipeline import index_pdf
from voicerag.vector_store import VectorStore


@pytest.fixture
def store():
    return VectorStore(name=f"t{uuid.uuid4().hex}")


def test_index_then_duplicate_is_skipped(make_pdf, store):
    emb, cfg = FakeEmbedder(), Settings()
    path = make_pdf("a.pdf", ["Gradient descent minimises loss.", "Adam is an optimiser."])
    first = index_pdf(path, cfg, emb, store)
    assert not first.already_indexed and first.chunk_count == 2
    n = store.count()

    second = index_pdf(path, cfg, emb, store)
    assert second.already_indexed and store.count() == n
    assert emb.document_calls == 1  # no wasted embedding work


def test_renamed_copy_is_detected_as_duplicate(make_pdf, store, tmp_path):
    emb, cfg = FakeEmbedder(), Settings()
    a = make_pdf("a.pdf", ["Same content."])
    b = tmp_path / "renamed.pdf"
    b.write_bytes(a.read_bytes())
    index_pdf(a, cfg, emb, store)
    assert index_pdf(b, cfg, emb, store).already_indexed


def test_scanned_pdf_not_indexed(make_pdf, store):
    with pytest.raises(NoExtractableTextError):
        index_pdf(make_pdf("scan.pdf", [""]), Settings(), FakeEmbedder(), store)
    assert store.count() == 0
