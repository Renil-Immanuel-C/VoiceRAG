
import pytest

from fakes import FakeEmbedder
from voicerag.config import Settings
from voicerag.embeddings import EmbeddingError
from voicerag.pdf_reader import NoExtractableTextError, PDFReadError
from voicerag.pipeline import index_pdf, index_pdf_bytes
from voicerag.vector_store import VectorStore


@pytest.fixture
def store():
    return VectorStore()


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


def test_interrupted_indexing_leaves_nothing_behind(make_pdf, store):
    class Failing(FakeEmbedder):
        def embed_documents(self, texts, on_progress=None):
            raise EmbeddingError("service went away")

    path = make_pdf("a.pdf", ["First page text.", "Second page text."])
    with pytest.raises(EmbeddingError):
        index_pdf(path, Settings(), Failing(), store)
    assert store.count() == 0
    assert index_pdf(path, Settings(), FakeEmbedder(), store).chunk_count == 2  # and it can be retried


def test_passage_limit_is_checked_before_using_the_embedding_quota(make_pdf, store):
    emb = FakeEmbedder()
    with pytest.raises(PDFReadError, match="too long to index"):
        index_pdf(make_pdf("a.pdf", ["One.", "Two.", "Three."]), Settings(max_chunks=2), emb, store)
    assert emb.document_calls == 0 and store.count() == 0


def test_stages_are_reported_when_they_start(make_pdf, store):
    seen = []

    class Recording(FakeEmbedder):
        def embed_documents(self, texts, on_progress=None):
            seen.append("service called")
            return super().embed_documents(texts, on_progress)

    data = make_pdf("a.pdf", ["One."]).read_bytes()
    index_pdf_bytes("a.pdf", data, Settings(), Recording(), store, on_stage=seen.append)
    assert seen == ["extracting", "embedding", "service called", "storing"]
    with pytest.raises(PDFReadError):
        index_pdf_bytes("b.pdf", b"nonsense", Settings(), Recording(), store, on_stage=seen.append)
    assert seen[4:] == ["extracting"]  # no later stage is claimed


def test_progress_is_reported(make_pdf, store):
    seen = []
    data = make_pdf("a.pdf", ["One.", "Two."]).read_bytes()
    index_pdf_bytes("a.pdf", data, Settings(), FakeEmbedder(), store, lambda done, total: seen.append((done, total)))
    assert seen == [(2, 2)]
