import pytest

from voicerag.chunking import chunk_pages, split_text
from voicerag.config import Settings
from voicerag.pdf_reader import PageText
from voicerag.text_cleaner import clean_pages, clean_text, remove_repeated_lines

SENTENCES = " ".join(f"Sentence number {i} talks about retrieval." for i in range(40))


def test_chunks_respect_size():
    chunks = split_text(SENTENCES, size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_chunks_do_not_cut_mid_sentence():
    for c in split_text(SENTENCES, size=200, overlap=50):
        assert c.endswith("retrieval.")
        assert c.startswith("Sentence")


def test_overlap_shares_text_between_neighbours():
    chunks = split_text(SENTENCES, size=200, overlap=80)
    first_last = chunks[0].split(". ")[-1]
    assert first_last in chunks[1]


def test_zero_overlap_has_no_shared_sentence():
    chunks = split_text(SENTENCES, size=200, overlap=0)
    assert chunks[0].split(". ")[-1] not in chunks[1]


def test_all_text_is_covered():
    chunks = split_text(SENTENCES, size=200, overlap=50)
    joined = " ".join(chunks)
    assert all(f"Sentence number {i} " in joined for i in range(40))


def test_giant_word_is_hard_split():
    chunks = split_text("x" * 500, size=100, overlap=10)
    assert all(len(c) <= 100 for c in chunks) and len(chunks) == 5


def test_empty_and_symbol_only_text_gives_no_chunks():
    assert split_text("", 100, 10) == []
    assert split_text("   \n\n  ---  ", 100, 10) == []


def test_invalid_parameters():
    with pytest.raises(ValueError):
        split_text("text", size=100, overlap=100)
    with pytest.raises(ValueError):
        Settings(chunk_size=100, chunk_overlap=200)


def test_chunk_ids_are_deterministic_and_unique():
    pages = [PageText(1, SENTENCES), PageText(2, SENTENCES)]
    a = chunk_pages(pages, "abc" * 20, "d.pdf", 200, 50)
    b = chunk_pages(pages, "abc" * 20, "d.pdf", 200, 50)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert len({c.chunk_id for c in a}) == len(a)
    assert {c.page for c in a} == {1, 2}
    assert a[0].metadata()["doc_name"] == "d.pdf"


def test_clean_text_fixes_hyphenation_and_whitespace():
    raw = "Retriev-\nal augmented   gener-\nation works\nwell.\n\n\n\nNew paragraph."
    assert clean_text(raw) == "Retrieval augmented generation works well.\n\nNew paragraph."


def test_clean_text_folds_ligatures():
    assert clean_text("ﬁne-tuning of ﬂoat") == "fine-tuning of float"


def test_repeated_header_and_page_numbers_removed():
    pages = [PageText(i, f"ACME Manual v2\nReal content {i}\n{i}") for i in range(1, 7)]
    out = remove_repeated_lines(pages)
    assert all("ACME" not in p.text for p in out)
    assert out[2].text == "Real content 3"


def test_short_documents_keep_repeated_lines():
    pages = [PageText(i, "Same line\nUnique " + str(i)) for i in (1, 2)]
    assert "Same line" in remove_repeated_lines(pages)[0].text


def test_clean_pages_drops_pages_that_become_empty():
    pages = [PageText(1, "Real text here."), PageText(2, "12")]
    assert [p.page for p in clean_pages(pages)] == [1]
