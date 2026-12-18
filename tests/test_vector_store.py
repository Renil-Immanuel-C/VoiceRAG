
import pytest

from fakes import FakeEmbedder
from voicerag.chunking import Chunk
from voicerag.vector_store import VectorStore


def chunk(doc, page, idx, text):
    return Chunk(f"{doc}-p{page}-c{idx}", doc, f"{doc}.pdf", page, idx, text)


@pytest.fixture
def store():
    return VectorStore()  # unique: in-memory client is shared


def add(store, chunks):
    store.add_chunks(chunks, FakeEmbedder().embed_documents([c.text for c in chunks]))


def test_add_count_and_list(store):
    add(store, [chunk("A", 1, 0, "cats purr"), chunk("A", 2, 0, "dogs bark"), chunk("B", 1, 0, "birds sing")])
    assert store.count() == 3
    docs = {d.doc_id: d for d in store.list_documents()}
    assert docs["A"].chunk_count == 2 and docs["A"].doc_name == "A.pdf"
    assert docs["B"].chunk_count == 1


def test_upsert_does_not_duplicate(store):
    c = [chunk("A", 1, 0, "cats purr")]
    add(store, c)
    add(store, c)
    assert store.count() == 1


def test_all_chunks_returns_everything(store):
    add(store, [chunk("A", 1, 0, "cats"), chunk("B", 2, 0, "dogs")])
    assert {(h.metadata["doc_id"], h.text) for h in store.all_chunks()} == {("A", "cats"), ("B", "dogs")}


def test_has_and_delete_document(store):
    add(store, [chunk("A", 1, 0, "cats"), chunk("A", 1, 1, "dogs"), chunk("B", 1, 0, "birds")])
    assert store.has_document("A") and not store.has_document("Z")
    assert store.delete_document("A") == 2
    assert not store.has_document("A") and store.has_document("B")
    assert store.delete_document("A") == 0


def test_query_returns_nearest_first_with_metadata(store):
    add(store, [chunk("A", 3, 0, "cats purr softly"), chunk("A", 4, 0, "rockets reach orbit")])
    hits = store.query(FakeEmbedder().embed_query("do cats purr"), k=2)
    assert hits[0].metadata["page"] == 3
    assert hits[0].distance < hits[1].distance


def test_query_filter_by_document(store):
    add(store, [chunk("A", 1, 0, "cats purr"), chunk("B", 1, 0, "cats purr too"), chunk("C", 1, 0, "cats")])
    q = FakeEmbedder().embed_query("cats purr")
    assert {h.metadata["doc_id"] for h in store.query(q, 5, ["B"])} == {"B"}
    assert {h.metadata["doc_id"] for h in store.query(q, 5, ["A", "B"])} == {"A", "B"}


def test_query_empty_store_and_k_larger_than_count(store):
    q = FakeEmbedder().embed_query("x")
    assert store.query(q, 5) == []
    add(store, [chunk("A", 1, 0, "x")])
    assert len(store.query(q, 10)) == 1


def test_length_mismatch_rejected(store):
    with pytest.raises(ValueError):
        store.add_chunks([chunk("A", 1, 0, "x")], [])


def test_data_persists_on_disk(tmp_path):
    s1 = VectorStore("m", tmp_path / "db", name="kept")
    add(s1, [chunk("A", 1, 0, "persistent fact")])
    del s1
    s2 = VectorStore("m", tmp_path / "db", name="kept")
    assert s2.count() == 1 and s2.has_document("A")


# ---- sessions ------------------------------------------------------------------------
def collection_names(store):
    return {c.name for c in store._client.list_collections()}


def test_sessions_cannot_see_or_delete_each_others_documents():
    mine, theirs = VectorStore("m"), VectorStore("m")  # same process, as on the server
    add(mine, [chunk("A", 1, 0, "my private salary figures")])
    add(theirs, [chunk("B", 1, 0, "cats")])
    q = FakeEmbedder().embed_query("salary figures")
    assert [d.doc_id for d in theirs.list_documents()] == ["B"] and not theirs.has_document("A")
    assert {h.metadata["doc_id"] for h in theirs.query(q, 10)} == {"B"}
    assert theirs.query(q, 10, ["A"]) == []  # not even when asking for the other document by id
    assert theirs.delete_document("A") == 0 and mine.count() == 1


def test_closing_a_session_deletes_its_data():
    store, other = VectorStore("m"), VectorStore("m")
    add(store, [chunk("A", 1, 0, "cats")])
    assert store.name in collection_names(other)
    store.close()
    store.close()  # harmless
    assert store.name not in collection_names(other) and other.name in collection_names(other)


def test_index_from_another_embedding_model_is_rejected(tmp_path):
    VectorStore("model-a", tmp_path / "db", name="kept")
    with pytest.raises(ValueError, match="model-a"):
        VectorStore("model-b", tmp_path / "db", name="kept")


def test_all_chunks_follows_changes_and_reading_order(store):
    add(store, [chunk("A", 2, 0, "second"), chunk("A", 1, 0, "first")])
    assert [h.text for h in store.all_chunks()] == ["first", "second"]
    add(store, [chunk("A", 3, 0, "third")])
    assert len(store.all_chunks()) == 3
    store.delete_document("A")
    assert store.all_chunks() == []


def test_a_document_can_be_copied_to_another_store_without_embedding_it_again(store):
    add(store, [chunk("A", 1, 0, "cats purr"), chunk("A", 2, 0, "dogs bark"), chunk("B", 1, 0, "birds sing")])
    other = VectorStore()
    assert store.copy_document_to("A", other) == 2
    assert {d.doc_id: d.chunk_count for d in other.list_documents()} == {"A": 2}
    assert store.count() == 3  # the original keeps its passages
    query = FakeEmbedder().embed_query("cats purr")
    assert other.query(query, 1)[0].text == store.query(query, 1, ["A"])[0].text == "cats purr"
    other.delete_document("A")
    assert store.has_document("A") and not other.count()  # still two separate collections
    assert store.copy_document_to("missing", other) == 0


def test_copying_between_embedding_models_is_refused(store):
    add(store, [chunk("A", 1, 0, "cats purr")])
    with pytest.raises(ValueError):
        store.copy_document_to("A", VectorStore("another-model"))
