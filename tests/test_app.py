"""UI tests using Streamlit's headless AppTest (no browser, no network: services are replaced with fakes)."""

import pathlib

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from fakes import FakeEmbedder
from voicerag.embeddings import EmbeddingError
from voicerag.generation import GenerationError, Generator

APP = str(pathlib.Path(__file__).resolve().parents[1] / "app.py")


class FakeChat:
    """Answers from a list; each item is a reply or an exception."""

    def __init__(self):
        self.replies, self.messages = [], []

    def complete(self, messages):
        return "What is the warranty period?"  # only used for follow-up rewriting

    def stream(self, messages):
        self.messages.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        yield "thinking", ""
        yield "token", reply


@pytest.fixture
def chat(monkeypatch):
    fake = FakeChat()
    for name in ("GROQ_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"):
        monkeypatch.setenv(name, "test")
    monkeypatch.setenv("VOICERAG_EMBED_MODEL", FakeEmbedder.model)
    monkeypatch.setenv("VOICERAG_MIN_SCORE", "0.2")  # fits the fake embedder
    monkeypatch.setattr("voicerag.embeddings.make_embedder", lambda settings: FakeEmbedder())
    monkeypatch.setattr("voicerag.llm.make_generator", lambda settings, model=None: Generator(fake))
    monkeypatch.setattr("voicerag.llm.list_chat_models", lambda settings: ["openai/gpt-oss-120b", "small-model"])
    return fake


@pytest.fixture
def app():
    st.cache_resource.clear()  # settings and workspace are cached; start fresh per test
    st.cache_data.clear()
    yield AppTest.from_file(APP, default_timeout=60)
    st.cache_resource.clear()


@pytest.fixture
def manual(make_pdf):
    path = make_pdf("manual.pdf", ["The robot cleans hard floors.", "The warranty period is 24 months."])
    return ("manual.pdf", path.read_bytes(), "application/pdf")


def ask(app, text):
    app.chat_input[0].set_value(text).run()
    assert not app.exception
    return app.session_state.messages


def button(app, label):
    return next(b for b in app.button if b.label == label)


def shown(app):
    return " ".join(str(e.value) for kind in (app.markdown, app.caption, app.warning, app.error, app.info) for e in kind)


# ---- before anything is uploaded ----------------------------------------------------------
def test_empty_state_guides_the_user(app, chat):
    app.run()
    assert not app.exception
    assert app.title[0].value == "Ask your documents"
    assert any("How it works" in s.value for s in app.subheader)
    assert app.chat_input[0].disabled  # can't ask before uploading anything


def test_missing_setup_is_explained_by_variable_name(app):
    app.run()
    assert not app.exception and "GROQ_API_KEY" in app.warning[0].value
    assert app.file_uploader[0].proto.disabled and app.chat_input[0].disabled


def test_sidebar_controls_present(app, chat):
    app.run()
    assert [s.label for s in app.slider] == ["Passages to read", "Minimum match"]
    assert button(app, "Clear conversation").disabled and button(app, "Start over").disabled
    assert any(t.label == "Read answers aloud" for t in app.toggle)
    assert app.selectbox[0].options == ["openai/gpt-oss-120b", "small-model"]


def test_minimum_match_defaults_to_the_setting(app, chat, monkeypatch):
    monkeypatch.setenv("VOICERAG_MIN_SCORE", "0.61")
    app.run()
    assert next(s for s in app.slider if s.label == "Minimum match").value == pytest.approx(0.61)


def test_privacy_note_names_who_receives_what(app, chat):
    app.run()
    assert "**Cloudflare** receives the text of your PDFs" in shown(app)
    assert "**Groq** receives your questions" in shown(app)


# ---- upload, ask, clear ---------------------------------------------------------------------
def test_upload_ask_and_follow_up(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    assert not app.exception and "Ready · 2 passages" in shown(app)

    chat.replies = ["The warranty period is 24 months 【1】.", "Yes [1]."]
    first = ask(app, "What is the warranty period?")[-1]
    assert first["answer"].cited[0].page == 2 and first["answer"].grounded
    assert "`page 2`" in " ".join(e.label for e in app.expander)

    ask(app, "And is that long?")
    history = [m["content"] for m in chat.messages[1]]
    assert "What is the warranty period?" in history
    assert "searched for" in shown(app)


def test_unrelated_question_is_refused_without_calling_the_model(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    reply = ask(app, "Who won football matches yesterday?")[-1]
    assert reply["answer"].refused and reply["answer"].cited == [] and chat.messages == []


def test_hidden_image_in_an_answer_is_not_rendered(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    chat.replies = ["24 months [1] ![x](https://evil.test/?q=secret)"]
    ask(app, "What is the warranty period?")
    assert "](http" not in shown(app)


def test_clear_conversation_keeps_documents(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    chat.replies = ["24 months [1]."]
    ask(app, "What is the warranty period?")
    button(app, "Clear conversation").click().run()
    assert app.session_state.messages == [] and "Ready · 2 passages" in shown(app)


def test_remove_everything(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    chat.replies = ["24 months [1]."]
    ask(app, "What is the warranty period?")
    button(app, "Start over").click().run()
    assert not app.exception and app.session_state.messages == []
    assert "No documents yet." in shown(app) and app.chat_input[0].disabled


def test_removing_a_file_from_the_uploader_deletes_its_document(app, chat, manual, make_pdf):
    other = ("other.pdf", make_pdf("other.pdf", ["Something else."]).read_bytes(), "application/pdf")
    app.run().file_uploader[0].set_value([manual, other]).run()
    assert "Ready · 2 passages" in shown(app) and "Ready · 1 passage" in shown(app)
    app.file_uploader[0].clear().run()
    assert not app.exception and "No documents yet." in shown(app)


# ---- failures and limits ------------------------------------------------------------------------
def test_bad_file_is_reported_and_the_app_stays_usable(app, chat, manual):
    app.run().file_uploader[0].set_value([("fake.pdf", b"not a pdf", "application/pdf"), manual]).run()
    assert not app.exception and "not a PDF" in app.error[0].value
    assert "Ready · 2 passages" in shown(app)


def test_failed_indexing_can_be_retried(app, chat, manual, monkeypatch):
    class Down(FakeEmbedder):
        def embed_documents(self, texts, on_progress=None):
            raise EmbeddingError("The embedding service could not be reached.")

    monkeypatch.setattr("voicerag.embeddings.make_embedder", lambda settings: Down())
    app.run().file_uploader[0].set_value(manual).run()
    assert "could not be reached" in app.error[0].value and "No documents yet." in shown(app)

    monkeypatch.setattr("voicerag.embeddings.make_embedder", lambda settings: FakeEmbedder())
    st.cache_resource.clear()
    button(app, "Try again").click().run()
    assert not app.exception and not app.error and "Ready · 2 passages" in shown(app)


def test_failed_answer_keeps_the_conversation_usable(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    chat.replies = [GenerationError("The answer service is busy."), "24 months [1]."]
    messages = ask(app, "What is the warranty period?")
    assert "busy" in app.error[0].value and messages[-1]["role"] == "user"

    ask(app, "What is the warranty period?")
    assert "stopped or failed before it was answered" in shown(app)
    assert len(chat.messages[1]) == 2  # the failed question isn't sent as history


def test_question_limit(app, chat, manual, monkeypatch):
    monkeypatch.setenv("VOICERAG_MAX_QUESTIONS_PER_HOUR", "1")
    app.run().file_uploader[0].set_value(manual).run()
    chat.replies = ["24 months [1]."]
    ask(app, "What is the warranty period?")
    assert len(ask(app, "What does the robot clean?")) == 2
    assert "limit of 1 questions an hour" in shown(app)


def test_document_limit(app, chat, manual, make_pdf, monkeypatch):
    monkeypatch.setenv("VOICERAG_MAX_DOCUMENTS", "1")
    other = ("other.pdf", make_pdf("other.pdf", ["Something else."]).read_bytes(), "application/pdf")
    app.run().file_uploader[0].set_value([manual, other]).run()
    assert "up to 1 documents" in app.error[0].value
