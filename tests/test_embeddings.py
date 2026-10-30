from types import SimpleNamespace

import ollama
import pytest

from voicerag.embeddings import DOC_PREFIX, QUERY_PREFIX, EmbeddingError, OllamaEmbedder


class StubClient:
    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail

    def embed(self, model, input):
        if self.fail:
            raise self.fail
        self.calls.append(list(input))
        return SimpleNamespace(embeddings=[[float(len(t))] for t in input])


def make(client, batch_size=2):
    e = OllamaEmbedder(batch_size=batch_size)
    e._client = client
    return e


def test_documents_are_batched_and_order_preserved():
    client = StubClient()
    vectors = make(client).embed_documents(["a", "bb", "ccc", "dddd", "eeeee"])
    assert [len(c) for c in client.calls] == [2, 2, 1]  # 5 texts, batch size 2
    assert len(vectors) == 5
    assert vectors[1][0] == len(DOC_PREFIX + "bb")  # order matches input


def test_prefixes_differ_for_documents_and_queries():
    client = StubClient()
    e = make(client)
    e.embed_documents(["x"])
    e.embed_query("x")
    assert client.calls[0][0] == DOC_PREFIX + "x"
    assert client.calls[1][0] == QUERY_PREFIX + "x"


def test_empty_query_rejected():
    with pytest.raises(EmbeddingError):
        make(StubClient()).embed_query("   ")


def test_missing_model_gives_helpful_error():
    err = ollama.ResponseError("model not found", 404)
    with pytest.raises(EmbeddingError, match="ollama pull"):
        make(StubClient(fail=err)).embed_query("hi")


def test_connection_failure_wrapped():
    with pytest.raises(EmbeddingError, match="Cannot reach Ollama"):
        make(StubClient(fail=ConnectionError("refused"))).embed_query("hi")


def test_no_texts_makes_no_calls():
    client = StubClient()
    assert make(client).embed_documents([]) == []
    assert client.calls == []
