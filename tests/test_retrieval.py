import time

import pytest

from fakes import FakeEmbedder
from voicerag.chunking import Chunk
from voicerag.retrieval import OVERVIEW_PASSAGES, Retriever, is_overview_question
from voicerag.vector_store import VectorStore

TEXTS = {
    ("A", 1): "transfer learning reuses a pretrained model on a small dataset",
    ("A", 2): "data augmentation creates extra training examples from existing images",
    ("B", 1): "the warranty covers hardware defects for two years",
}


@pytest.fixture
def retriever():
    store = VectorStore()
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


# ---- questions about the whole document --------------------------------------------------
@pytest.mark.parametrize(
    "question",
    ["What is this document about?", "Summarise the key points", "Give me a short overview of this report", "tl;dr",
     "What are the main topics covered?", "Can you summarize this PDF in simple terms?"],
)
def test_whole_document_questions_are_recognised(question):
    assert is_overview_question(question)


@pytest.mark.parametrize(
    "question",
    ["What is the weather about?", "Summarise the warranty terms", "What is transfer learning?", "Hello", "Why?", "",
     "What are the key points about battery charging?", "What is the capital of France?"],
)
def test_questions_that_name_a_subject_are_not_overviews(question):
    assert not is_overview_question(question)


def build(pages_by_doc, **options):
    store, emb = VectorStore("fake"), FakeEmbedder()
    chunks = [
        Chunk(f"{d}-{p}", d, f"{d}.pdf", p, 0, t) for d, pages in pages_by_doc.items() for p, t in enumerate(pages, 1)
    ]
    store.add_chunks(chunks, emb.embed_documents([c.text for c in chunks]))
    return Retriever(emb, store, **options)


def words(seed, n=60):
    return " ".join(f"w{seed}x{i}" for i in range(n))


def test_overview_includes_opening_summary_and_later_pages_in_order():
    pages = ["Annual Report", "Annual Report", *[words(i) for i in range(3, 40)], "Conclusion " + words(99)]
    found = build({"A": pages}, min_score=0.9).retrieve("What is this document about?")
    numbers = [c.page for c in found]
    assert {c.match for c in found} == {"overview"} and len(found) <= OVERVIEW_PASSAGES
    assert numbers == sorted(numbers) and numbers[0] == 1
    assert 2 not in numbers  # the repeated title page doesn't use up a place
    assert {3, 4} <= set(numbers) and 40 in numbers and any(5 < n < 40 for n in numbers)


def test_overview_covers_every_selected_document():
    r = build({d: [words(f"{d}{i}") for i in range(12)] for d in "ABC"})
    assert {c.doc_id for c in r.retrieve("Summarise the documents")} == {"A", "B", "C"}
    assert {c.doc_id for c in r.retrieve("Summarise the documents", doc_ids=["B"])} == {"B"}


def test_overview_of_a_one_page_document():
    assert [c.page for c in build({"A": ["A tiny note."]}).retrieve("What is this about?")] == [1]


# ---- keyword evidence, repeated content, size ------------------------------------------------
def test_exact_rare_term_is_found_even_below_the_threshold():
    r = build({"A": [words(1), words(2) + " error E07 dustbin missing", words(3)]}, min_score=0.99)
    found = r.retrieve("What does E07 mean?")
    assert [(c.page, c.match) for c in found] == [(2, "keyword")]


def test_one_shared_word_is_not_enough_evidence():
    r = build({"A": [words(1) + " published 2018", words(2)]}, min_score=0.99)
    assert r.retrieve("Who won the 2018 FIFA World Cup?") == []


def test_repeated_passages_take_one_place():
    r = build({"A": ["the warranty covers defects for two years"] * 6 + ["the warranty excludes water damage"]}, top_k=4)
    texts = [c.text for c in r.retrieve("what does the warranty cover")]
    assert len(texts) == len(set(texts)) == 2


def test_large_document_returns_the_right_page_quickly():
    pages = [words(i, 100) for i in range(1500)]
    pages[1234] += " the reactor coolant temperature is 285 degrees"
    r = build({"A": pages}, min_score=0.2)
    started = time.perf_counter()
    found = r.retrieve("What is the reactor coolant temperature?")
    assert found[0].page == 1235 and time.perf_counter() - started < 3


def test_question_model_must_match_index_model():
    emb = FakeEmbedder()
    with pytest.raises(ValueError, match="other-model"):
        Retriever(emb, VectorStore("other-model"))


def test_empty_store():
    assert Retriever(FakeEmbedder(), VectorStore()).retrieve("What is this document about?") == []
