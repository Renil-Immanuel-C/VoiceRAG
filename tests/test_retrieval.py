import uuid

import pytest

from fakes import FakeEmbedder
from voicerag.chunking import Chunk
from voicerag.retrieval import Retriever
from voicerag.vector_store import VectorStore

TEXTS = {
    ("A", 1): "transfer learning reuses a pretrained model on a small dataset",
    ("A", 2): "data augmentation creates extra training examples from existing images",
    ("B", 1): "the warranty covers hardware defects for two years",
}


@pytest.fixture
def retriever():
    store = VectorStore(name=f"t{uuid.uuid4().hex}")
    emb = FakeEmbedder()
    chunks = [Chunk(f"{d}-{p}", d, f"{d}.pdf", p, 0, t) for (d, p), t in TEXTS.items()]
    store.add_chunks(chunks, emb.embed_documents([c.text for c in chunks]))
    return Retriever(emb, store, top_k=2)


def test_most_relevant_chunk_ranks_first_with_source(retriever):
    top = retriever.retrieve("what is transfer learning with a pretrained model")[0]
    assert (top.doc_name, top.page) == ("A.pdf", 1)
    assert 0 < top.score <= 1


def test_top_k_limits_results(retriever):
    assert len(retriever.retrieve("model", top_k=1)) == 1
    assert len(retriever.retrieve("model", top_k=3)) == 3


def test_scores_are_sorted_descending(retriever):
    scores = [r.score for r in retriever.retrieve("training examples", top_k=3)]
    assert scores == sorted(scores, reverse=True)


def test_threshold_filters_unrelated_question(retriever):
    assert retriever.retrieve("zebra giraffe savannah", min_score=0.3) == []


def test_document_filter(retriever):
    results = retriever.retrieve("model", top_k=3, doc_ids=["B"])
    assert {r.doc_id for r in results} == {"B"}
