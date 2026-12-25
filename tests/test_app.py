"""UI tests using Streamlit's headless AppTest (no browser, no network: services are replaced with fakes)."""

import json
import pathlib
import re

import pytest
import streamlit as st
from streamlit.runtime.scriptrunner import RerunData, get_script_run_ctx
from streamlit.testing.v1 import AppTest

from fakes import FakeEmbedder
from voicerag.embeddings import EmbeddingError
from voicerag.generation import GenerationError, Generator
from voicerag.workspace import Workspace

PROMPTS = [
    "Summarise my document.", "Find the important points.", "Explain a specific section.", "Ask a question about my PDF.",
]
APP = str(pathlib.Path(__file__).resolve().parents[1] / "app.py")


STOPPED = object()  # a reply during which the visitor presses Stop


def press_stop():
    """What a press on a button does to a running script. AppTest itself can only press one between two runs."""
    run = get_script_run_ctx()
    assert any("stop-answer" in widget for widget in run.shared.widget_ids_this_run.snapshot())  # it is on the page while the answer is written
    run.script_requests.request_rerun(RerunData())


class FakeChat:
    """Answers from a list; each item is a reply or an exception."""

    def __init__(self):
        self.replies, self.messages = [], []

    def complete(self, messages):
        """The small model: rewrites follow-ups, and finds that everything else has nothing to do with the documents."""
        follow_up = "Conversation:\n(none)" not in messages[-1]["content"]
        return json.dumps({"kind": "search", "question": "What is the warranty period?"} if follow_up else {"kind": "general"})

    def stream(self, messages):
        self.messages.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        yield "thinking", ""
        if reply is STOPPED:
            press_stop()
            reply = "An unfinished answer"
        yield "token", reply


@pytest.fixture
def chat(monkeypatch):
    fake = FakeChat()
    for name in ("GROQ_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"):
        monkeypatch.setenv(name, "test")
    monkeypatch.setenv("VOICERAG_EMBED_MODEL", FakeEmbedder.model)
    monkeypatch.setenv("VOICERAG_MIN_SCORE", "0.2")  # fits the fake embedder
    monkeypatch.setattr("voicerag.embeddings.make_embedder", lambda settings: FakeEmbedder())
    monkeypatch.setattr("voicerag.llm.make_generator", lambda settings, model=None, budget=None: Generator(fake))
    monkeypatch.setattr("voicerag.llm.list_chat_models", lambda settings: ["openai/gpt-oss-120b", "small-model"])
    return fake


@pytest.fixture(autouse=True)
def workspaces(monkeypatch):
    """The workspaces the app creates, so tests can look inside (the app itself keeps them private)."""
    created = []

    class Recorded(Workspace):
        def __init__(self, settings):
            super().__init__(settings)
            created.append(self)

    monkeypatch.setattr("voicerag.workspace.Workspace", Recorded)
    return created


@pytest.fixture
def app(workspaces):
    st.cache_resource.clear()  # settings and workspace are cached; start fresh per test
    st.cache_data.clear()
    test = AppTest.from_file(APP, default_timeout=60)
    test.workspace = lambda: workspaces[-1]
    test.top_bar_title = lambda: component_data(test, "top-bar")["title"]
    yield test
    st.cache_resource.clear()


@pytest.fixture
def manual(make_pdf):
    path = make_pdf("manual.pdf", ["The robot cleans hard floors.", "The warranty period is 24 months."])
    return ("manual.pdf", path.read_bytes(), "application/pdf")


def component_data(app, key):
    """The data app.py gave the custom component with this key."""
    from streamlit.testing.v1.element_tree import Block

    found = []

    def walk(node):
        if isinstance(node, Block):
            for child in node.children.values():
                walk(child)
        elif getattr(node.proto, "component_name", None) and str(node.proto.id).endswith("-" + key):
            found.append(json.loads(node.proto.json))

    walk(app.main)
    walk(app.sidebar)
    return found[0]


def ask(app, text):
    app.chat_input[0].set_value(text).run()
    assert not app.exception
    return app.workspace().chat.messages


def button(app, label):
    """By its text. The suggestion cards have a description behind it."""
    return next(b for b in app.button if b.label.partition(" :small[")[0] == label)


def shown(app):
    return " ".join(str(e.value) for kind in (app.markdown, app.caption, app.warning, app.error, app.info) for e in kind)


def shown_outside_menus(app):
    """Like shown(), without what popovers hold (they list other chats' documents to add, for example)."""
    from streamlit.testing.v1.element_tree import Block

    out = []

    def walk(node):
        if isinstance(node, Block):
            if node.type != "popover":
                for child in node.children.values():
                    walk(child)
        elif node.type in ("markdown", "caption", "alert"):
            out.append(str(node.value))

    walk(app.main)
    walk(app.sidebar)
    return " ".join(out)


def go(app, page):
    """Open one of the app's pages, as its address or a link in the sidebar would."""
    app.switch_page(f"app_pages/{page}.py").run()
    assert not app.exception
    return app


# ---- before anything is uploaded ----------------------------------------------------------
def test_empty_state_guides_the_user(app, chat):
    app.run()
    assert not app.exception
    html = " ".join(str(h.value) for h in app.get("html"))
    assert re.sub("<[^>]+>", "", html).count("Your documents, understood.") == 1 and all(f"Your {x}." in html for x in ("documents", "answers", "voice"))
    assert app.chat_input[0].disabled  # can't ask before uploading anything
    assert not any(button(app, text).disabled for text in PROMPTS)
    assert "Add a PDF to begin" in shown(app)


def test_loading_screen_is_there_for_the_first_run_only(app, chat):
    page = lambda: " ".join(str(h.value) for h in app.get("html"))  # noqa: E731
    assert 'class="vr-splash"' not in page()
    app.run()
    assert 'class="vr-splash"' in page()
    app.run()
    assert 'class="vr-splash"' not in page()


def test_stylesheet_survives_streamlits_sanitizer(app, chat):
    """st.html drops a <style> element completely if its text contains something that looks like a tag."""
    app.run()
    css = next(str(h.value) for h in app.get("html") if "<style>" in str(h.value))
    inside = css.partition("<style>")[2].rpartition("</style>")[0]
    assert "--i-arrow-up-right" in inside and not re.search(r"<[\w/!]", inside)
    used = set(re.findall(r"var\(--i-([\w-]+)", inside + (pathlib.Path(APP).parent / "ui" / "speech.css").read_text(encoding="utf-8")))
    assert used == {f.stem for f in (pathlib.Path(APP).parent / "ui" / "icons").glob("*.svg")}


@pytest.mark.parametrize("text", PROMPTS)
def test_suggestion_picked_before_the_upload_runs_afterwards(app, chat, manual, text):
    app.run()
    button(app, text).click().run()
    assert f"this comes next: **{text}**" in shown(app) and not chat.messages
    app.file_uploader[0].set_value(manual).run()
    assert not app.exception
    asked = [m for m in app.chat_message if m.name == "user"]
    if text in PROMPTS[:2]:
        assert len(asked) == 1 and text in asked[0].markdown[0].value
    else:
        assert not asked and not chat.messages
        assert app.chat_input[0].value == ("Explain the section about " if text == PROMPTS[2] else "")


def test_missing_setup_is_explained_by_variable_name(app):
    app.run()
    assert not app.exception and "GROQ_API_KEY" in app.warning[0].value
    assert app.file_uploader[0].proto.disabled and app.chat_input[0].disabled


def test_keys_added_after_the_app_started_are_picked_up(app, monkeypatch):
    """Hosted secrets can be saved after the server has run once: the app must not remember "missing"."""
    app.run()
    assert "GROQ_API_KEY" in app.warning[0].value
    for name in ("GROQ_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"):
        monkeypatch.setenv(name, "test")
    app.run()
    assert not app.exception and not app.warning and not app.file_uploader[0].proto.disabled


def test_sidebar_controls_present(app, chat):
    app.run()
    assert [s.label for s in app.slider] == ["Passages to read", "Minimum match"]
    assert button(app, "Clear conversation").disabled
    assert [link.label for link in app.get("page_link")] == ["Privacy & data", "About VoiceRAG"]
    assert any(t.label == "Read answers aloud" for t in app.toggle)
    assert app.selectbox[0].options == ["openai/gpt-oss-120b", "small-model"]


def test_minimum_match_defaults_to_the_setting(app, chat, monkeypatch):
    monkeypatch.setenv("VOICERAG_MIN_SCORE", "0.61")
    app.run()
    assert next(s for s in app.slider if s.label == "Minimum match").value == pytest.approx(0.61)


def html_of(app):
    return " ".join(str(h.value) for h in app.get("html"))


QUESTIONS = (
    "Is my data saved?", "Is my PDF kept?", "Who else receives my data?", "Is my voice recorded?", "Is reading aloud sent anywhere?",
    "Is anything tracked?", "How do I delete my data?", "How are answers produced?", "What about a harmful PDF?", "Are the API keys safe?",
    "Are there usage limits?", "How is it tested?",
)


def test_privacy_page_answers_short_questions_and_names_who_receives_what(app, chat):
    go(app.run(), "privacy")
    page = html_of(app)
    for question in QUESTIONS:
        assert f"<summary>{question}</summary>" in page, question
    assert page.count("<details") == page.count("<summary>") == len(QUESTIONS)
    assert page.count(" open>") == 1 and '<details class="vr-faq" open><summary>Is my data saved?' in page  # only the first starts open
    assert "<b>Cloudflare</b> receives passage text" in page and "<b>Groq</b> receives your question, the recent conversation" in page
    assert "only to transcribe it with <b>Groq</b>" in page and "voice installed on your device" in page
    assert "Nothing is written to disk" in page and "never sent to your browser" in page and "It never switches to a paid service" in page
    links = re.findall(r'<a href="([^"]+)"([^>]*)>', page)
    assert links and all(url.startswith("https://") and 'target="_blank"' in rest and "noopener noreferrer" in rest for url, rest in links)
    assert "developers.cloudflare.com" in page and "console.groq.com" in page
    # the tracking answer separates what VoiceRAG does from what its host may do, and promises no more than that
    assert "VoiceRAG adds no analytics, advertising trackers or accounts of its own" in page
    assert "Streamlit Community Cloud" in page and "may collect its own usage and diagnostic data" in page
    assert "No account or trackers of its own" in page
    assert "Back to workspace" in [link.label for link in app.get("page_link")]
    assert button(app, "Clear session").disabled and button(app, "Clear this conversation").disabled


# ---- upload, ask, clear ---------------------------------------------------------------------
def test_upload_ask_and_follow_up(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    assert not app.exception and "Ready · 2 pages · 2 passages" in shown(app)

    chat.replies = ["The warranty period is 24 months 【1】.", "Yes [1]."]
    first = ask(app, "What is the warranty period?")[-1]
    assert first["answer"].cited[0].page == 2 and first["answer"].grounded
    sources = next(str(h.value) for h in app.get("html") if 'class="vr-src"' in str(h.value))
    assert "<b>manual.pdf</b>" in sources and "<b>Page 2</b>" in sources and "The warranty period is 24 months." in sources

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
    assert "evil.test" in shown(app)  # visible as text...
    assert "](http" not in shown(app).split("How they handle data")[0]  # ...but not as an image or a link
    assert not any("](http" in m.value for message in app.chat_message for m in [*message.markdown, *message.caption])


def test_clear_conversation_keeps_documents(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    chat.replies = ["24 months [1]."]
    ask(app, "What is the warranty period?")
    button(app, "Clear conversation").click().run()
    assert app.workspace().chat.messages == [] and "Ready · 2 pages · 2 passages" in shown(app)


def test_remove_everything(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    chat.replies = ["24 months [1]."]
    ask(app, "What is the warranty period?")
    go(app, "privacy")
    button(app, "Clear session").click().run()
    assert not app.exception and app.workspace().chat.messages == []
    go(app, "workspace")
    assert "No documents yet." in shown(app) and app.chat_input[0].disabled


def test_removing_one_document_keeps_the_others(app, chat, manual, make_pdf):
    other = ("other.pdf", make_pdf("other.pdf", ["Something else."]).read_bytes(), "application/pdf")
    app.run().file_uploader[0].set_value([manual, other]).run()
    assert "Ready · 2 pages · 2 passages" in shown(app) and "Ready · 1 page · 1 passage" in shown(app)
    assert not app.file_uploader[0].value  # the list of documents is the only list, so the two can't disagree
    button(app, "Remove").click().run()
    assert not app.exception and [d.doc_name for d in app.workspace().chat.store.list_documents()] == ["other.pdf"]
    app.run()
    assert len(app.workspace().chat.store.list_documents()) == 1  # a removed document doesn't come back


# ---- suggestions ------------------------------------------------------------------------------
@pytest.mark.parametrize("prompt", PROMPTS[:2])
def test_suggestions_that_ask_straight_away_read_the_whole_document(app, chat, manual, prompt):
    app.run().file_uploader[0].set_value(manual).run()
    chat.replies = ["It is a robot manual [1]."]
    button(app, prompt).click().run()
    question, reply = app.workspace().chat.messages
    assert not app.exception and question["content"] == prompt
    assert [p.page for p in reply["answer"].sources] == [1, 2] and reply["answer"].grounded
    assert app.workspace().allowance.used == 1 and not any(b.label in PROMPTS for b in app.button)
    app.run()
    assert len(app.workspace().chat.messages) == 2  # not asked again


def test_suggestions_that_need_more_words_wait_for_them(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    button(app, "Explain a specific section.").click().run()
    assert app.chat_input[0].proto.value == "Explain the section about " and app.chat_input[0].proto.set_value
    assert app.workspace().chat.focus and app.workspace().chat.messages == [] and app.workspace().allowance.used == 0

    button(app, "Ask a question about my PDF.").click().run()
    assert app.workspace().chat.messages == [] and app.workspace().allowance.used == 0


# ---- failures and limits ------------------------------------------------------------------------
def test_bad_file_is_reported_and_the_app_stays_usable(app, chat, manual):
    app.run().file_uploader[0].set_value([("fake.pdf", b"not a pdf", "application/pdf"), manual]).run()
    assert not app.exception and "not a PDF" in app.error[0].value
    assert "Ready · 2 pages · 2 passages" in shown(app)


def test_failed_indexing_can_be_retried(app, chat, manual, monkeypatch):
    class Flaky(FakeEmbedder):
        down = True

        def embed_documents(self, texts, on_progress=None):
            if self.down:
                raise EmbeddingError("The embedding service could not be reached.")
            return super().embed_documents(texts, on_progress)

    service = Flaky()
    monkeypatch.setattr("voicerag.embeddings.make_embedder", lambda settings: service)
    app.run().file_uploader[0].set_value(manual).run()
    assert "could not be reached" in app.error[0].value and "No documents yet." in shown(app)

    service.down = False
    button(app, "Try again").click().run()
    assert not app.exception and not app.error and "Ready · 2 pages · 2 passages" in shown(app)


def test_failed_answer_keeps_the_conversation_usable(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    chat.replies = [GenerationError("The answer service is busy."), "24 months [1]."]
    messages = ask(app, "What is the warranty period?")
    assert "busy" in app.error[0].value and messages[-1]["role"] == "user"

    ask(app, "What is the warranty period?")
    assert "stopped or failed before it was answered" in shown(app)
    assert len(chat.messages[1]) == 2  # the failed question isn't sent as history


@pytest.mark.parametrize("start", ["typed", "suggested", "repeated"])
def test_every_question_can_be_stopped(app, chat, manual, start):
    app.run().file_uploader[0].set_value(manual).run()
    if start == "typed":
        chat.replies = [STOPPED]
        ask(app, "What is the warranty period?")
    elif start == "suggested":
        chat.replies = [STOPPED]
        button(app, "Summarise my document.").click().run()
    else:
        chat.replies = [GenerationError("The answer service is busy."), STOPPED]
        ask(app, "What is the warranty period?")
        button(app, "Try again").click().run()
    assert not app.exception and [m["role"] for m in app.workspace().chat.messages] == ["user"]
    assert "stopped or failed before it was answered" in shown(app) and "unfinished" not in shown(app)
    assert "19 of 20 questions left" in str(app.get("progress")[0].proto)
    assert not [b for b in app.button if b.key == "stop-answer"]  # only there while an answer is written

    chat.replies = ["24 months [1]."]
    assert ask(app, "What is the warranty period?")[-1]["content"] == "24 months [1]."


def test_failed_answer_can_be_tried_again(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    chat.replies = [GenerationError("The answer service is busy."), "24 months [1]."]
    ask(app, "What is the warranty period?")
    button(app, "Try again").click().run()
    messages = app.workspace().chat.messages
    assert not app.exception and not app.error and [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[0]["content"] == "What is the warranty period?" and app.workspace().allowance.used == 1


def test_unexpected_failure_is_explained_without_details(app, chat, manual, monkeypatch):
    app.run().file_uploader[0].set_value(manual).run()

    def broken(*args, **kwargs):
        raise RuntimeError("secret path C:/x")

    monkeypatch.setattr("voicerag.vector_store.VectorStore.query", broken)
    ask(app, "What is the warranty period?")
    assert "Something went wrong while searching" in app.error[0].value and "secret" not in shown(app)
    assert app.workspace().allowance.used == 0


def test_file_that_can_never_work_is_dismissed_not_retried(app, chat, make_pdf):
    scan = ("scan.pdf", make_pdf("scan.pdf", [""]).read_bytes(), "application/pdf")
    app.run().file_uploader[0].set_value(scan).run()
    assert "no text in it" in app.error[0].value and not any(b.label == "Try again" for b in app.button)
    button(app, "Dismiss").click().run()
    assert not app.error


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
    assert "up to 1 documents across all your chats" in app.error[0].value


# ---- several chats ----------------------------------------------------------------------------------
def pdf(make_pdf, name, text):
    return (name, make_pdf(name, [text]).read_bytes(), "application/pdf")


def chat_titles(app):
    return [c.title for c in app.workspace().chats.values()]


def test_five_chats_with_separate_documents_and_history(app, chat, make_pdf):
    app.run()
    topics = ["robot", "camera", "kettle", "bicycle", "piano"]
    for i, topic in enumerate(topics):
        if i:
            button(app, "New chat").click().run()
        assert app.workspace().chat.messages == [] and "No documents yet." in shown(app)
        app.file_uploader[0].set_value(pdf(make_pdf, f"{topic}.pdf", f"The {topic} warranty lasts {i + 2} years.")).run()
        chat.replies = [f"{i + 2} years [1]."]
        reply = ask(app, f"How long does the {topic} warranty last?")[-1]
        assert {p.doc_name for p in reply["answer"].sources} == {f"{topic}.pdf"}  # nothing from the other chats
        sent = str(chat.messages[-1])
        assert not any(other in sent for other in topics if other != topic)

    assert chat_titles(app) == [t.title() for t in topics] and button(app, "New chat").disabled  # named after their documents
    button(app, "Camera").click().run()
    assert not app.exception and [m["content"] for m in app.workspace().chat.messages][1] == "3 years [1]."
    page = shown_outside_menus(app)  # the "Add existing document" menu lists the others on purpose
    assert "camera.pdf" in page and not any(f"{t}.pdf" in page for t in topics if t != "camera")


def test_question_about_another_chats_document_finds_nothing(app, chat, manual, make_pdf):
    app.run().file_uploader[0].set_value(manual).run()
    button(app, "New chat").click().run()
    app.file_uploader[0].set_value(pdf(make_pdf, "other.pdf", "Bananas grow quickly.")).run()
    reply = ask(app, "What is the warranty period?")[-1]
    assert reply["answer"].sources == [] and chat.messages == []


def test_switching_away_and_back_keeps_documents_and_removal_still_works(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    button(app, "New chat").click().run()
    button(app, "Manual").click().run()
    app.run()
    assert not app.exception and "Ready · 2 pages · 2 passages" in shown(app)
    button(app, "Remove").click().run()
    assert "No documents yet." in shown(app)


def test_rename_and_delete_a_chat(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    app.text_input[0].set_value("  Robot   manual ").run()
    assert chat_titles(app) == ["Robot manual"]
    app.text_input[0].set_value("   ").run()
    assert chat_titles(app) == ["Robot manual"]  # an empty name is ignored

    button(app, "New chat").click().run()
    assert chat_titles(app) == ["Robot manual", "Chat 1"]
    button(app, "Robot manual").click().run()
    removed = app.workspace().chat.store
    button(app, "Delete chat").click().run()
    assert not app.exception and chat_titles(app) == ["Chat 1"] and "No documents yet." in shown(app)
    with pytest.raises(Exception):
        removed.count()  # its collection is gone, not just hidden


def test_document_limit_is_shared_by_all_chats(app, chat, manual, make_pdf, monkeypatch):
    monkeypatch.setenv("VOICERAG_MAX_DOCUMENTS", "1")
    app.run().file_uploader[0].set_value(manual).run()
    button(app, "New chat").click().run()
    app.file_uploader[0].set_value(pdf(make_pdf, "other.pdf", "Something else.")).run()
    assert "across all your chats" in app.error[0].value


def test_start_over_deletes_every_chat_but_not_the_count(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    chat.replies = ["24 months [1]."]
    ask(app, "What is the warranty period?")
    button(app, "New chat").click().run()
    go(app, "privacy")
    button(app, "Clear session").click().run()
    go(app, "workspace")
    assert chat_titles(app) == ["Chat 1"] and "No documents yet." in shown(app)
    assert app.workspace().chat.messages == [] and app.workspace().allowance.used == 1


# ---- the visitor's own question allowance ---------------------------------------------------------------
def usage(app):
    return app.get("progress")[0].proto.text


def test_allowance_is_shared_warns_at_80_percent_and_then_blocks(app, chat, manual, monkeypatch):
    monkeypatch.setenv("VOICERAG_QUESTIONS_PER_DAY", "5")
    app.run().file_uploader[0].set_value(manual).run()
    assert usage(app) == "5 of 5 questions left today"
    chat.replies = ["24 months [1]."] * 5
    for _ in range(2):
        ask(app, "What is the warranty period?")
    button(app, "New chat").click().run()
    app.file_uploader[0].set_value(manual).run()
    ask(app, "What is the warranty period?")
    assert usage(app) == "2 of 5 questions left today" and not app.warning

    ask(app, "What is the warranty period?")
    assert app.warning[0].value.startswith("You've used 4 of your 5 questions today. You have 1 question left")
    ask(app, "What is the warranty period?")
    assert usage(app) == "0 of 5 questions left today"
    assert app.warning[0].value.startswith("You've reached today's question allowance. Your allowance resets at midnight UTC")

    for title in ("Manual", "Manual (2)"):
        button(app, title).click().run()
        before, calls = len(app.workspace().chat.messages), len(chat.messages)
        assert app.chat_input[0].disabled
        app.chat_input[0].proto.disabled = False  # a modified page could send it anyway
        ask(app, "What is the warranty period?")
        assert len(app.workspace().chat.messages) == before and len(chat.messages) == calls


def test_failed_answers_are_not_counted(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    chat.replies = [GenerationError("The answer service is busy.")]
    ask(app, "What is the warranty period?")
    assert app.workspace().allowance.used == 0 and app.workspace().questions._events  # still counts as an attempt


def test_visitors_see_nothing_about_the_shared_quota(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    texts = shown(app).lower() + str([getattr(e, "help", "") for e in app.selectbox]).lower()
    assert "quota" not in texts and "free allowance" not in texts and "daily limit" not in texts


# ---- reading aloud ------------------------------------------------------------------------------------------
def test_read_aloud_switch_reads_the_latest_answer_and_new_ones(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    chat.replies = ["24 months [1].", "Yes [1]."]
    first = ask(app, "What is the warranty period?")[-1]["id"]
    assert app.workspace().chat.autoplay is None

    switch = next(t for t in app.toggle if t.label == "Read answers aloud")
    switch.set_value(True).run()
    assert app.workspace().chat.autoplay[0] == first
    second = ask(app, "What is the warranty period again?")[-1]["id"]
    assert app.workspace().chat.autoplay[0] == second
    next(t for t in app.toggle if t.label == "Read answers aloud").set_value(False).run()
    assert app.workspace().chat.autoplay is None


# ---- titles, About, credit, answer actions and the source panel ------------------------------------------------
def html_of(app):
    return " ".join(str(h.value) for h in app.get("html"))


def test_chats_are_named_after_their_document_or_first_question(app, chat, manual, make_pdf):
    app.run().file_uploader[0].set_value(manual).run()
    assert chat_titles(app) == ["Manual"]
    button(app, "New chat").click().run()
    app.file_uploader[0].set_value(pdf(make_pdf, "scan_0012.pdf", "The lease ends in June.")).run()
    assert chat_titles(app) == ["Manual", "Chat 1"]  # the file name says nothing
    chat.replies = ["In June [1]."]
    ask(app, "When does the lease end?")
    assert chat_titles(app) == ["Manual", "Lease End"]
    assert "Ready · 1 page · 1 passage" in shown(app)


def test_about_page_and_creator_credit(app, chat):
    app.run()
    credit = next(str(h.value) for h in app.get("html") if "vr-credit" in str(h.value))
    assert 'href="https://renilimmanuel.netlify.app/" target="_blank" rel="noopener noreferrer"' in credit and "Renil Immanuel" in credit
    go(app, "about")
    page = html_of(app)
    assert 'href="https://renilimmanuel.netlify.app/" target="_blank" rel="noopener noreferrer">Visit my portfolio' in page
    assert "designed and built by <b>Renil Immanuel</b>" in page and "Your documents." in page
    assert all(f"<b>{name}</b>" in page for name, _ in __import__("voicerag.about", fromlist=["TECHNOLOGY"]).TECHNOLOGY)
    assert app.top_bar_title() == "About VoiceRAG"


def test_regenerate_asks_the_latest_question_again(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    chat.replies = ["24 months [1].", "Two years [1]."]
    ask(app, "What is the warranty period?")
    assert not [b for b in app.button if b.key == "regenerate"][0].disabled
    button(app, "Regenerate").click().run()
    messages = app.workspace().chat.messages
    assert [m["content"] for m in messages] == ["What is the warranty period?", "Two years [1]."]
    assert "18 of 20 questions left" in usage(app)  # it is a new question


def test_source_panel_shows_only_cited_stored_passages(app, chat, make_pdf):
    two = ("two.pdf", make_pdf("two.pdf", ["The warranty period is 24 months.", "The warranty covers the battery."]).read_bytes(), "application/pdf")
    app.run().file_uploader[0].set_value(two).run()
    chat.replies = ["24 months [1], battery included [2]."]
    answer = ask(app, "What does the warranty cover?")[-1]
    cited = [answer["answer"].sources.index(p) + 1 for p in answer["answer"].cited]
    app.workspace().chat.context = (answer["id"], cited[0])
    app.run()
    panel = shown(app)
    assert f"Source [{cited[0]}]" in html_of(app) and "two.pdf" in panel and "page" in panel
    assert answer["answer"].sources[cited[0] - 1].text in panel  # the stored passage, word for word
    if len(cited) > 1:
        button(app, "Next").click().run()
        assert app.workspace().chat.context == (answer["id"], cited[1])
    button(app, "Close source").click().run()
    assert app.workspace().chat.context is None and "Source [" not in html_of(app)


def test_messages_carry_their_time(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    chat.replies = ["24 months [1]."]
    messages = ask(app, "What is the warranty period?")
    assert all(m.get("at", "").endswith("+00:00") for m in messages)
    assert html_of(app).count('<time class="vr-time" datetime=') == 2


# ---- pages, reusing documents, PureVoice and the app-wide limit -------------------------------------------------------------
def test_pages_keep_the_conversation(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    chat.replies = ["24 months [1]."]
    ask(app, "What is the warranty period?")
    before = list(app.workspace().chat.messages)
    go(app, "privacy")
    assert not app.chat_input and app.top_bar_title() == "Privacy & data"
    go(app, "about")
    go(app, "workspace")
    assert app.workspace().chat.messages == before and app.top_bar_title() == "Manual"
    assert "24 months" in shown(app)


def test_opening_a_chat_from_a_page_goes_back_to_the_workspace(app, chat, manual):
    app.run().file_uploader[0].set_value(manual).run()
    go(app, "about")
    button(app, "New chat").click().run()
    assert not app.exception and app.chat_input  # the workspace, with the new chat
    assert chat_titles(app) == ["Manual", "Chat 1"] and app.workspace().chat.title == "Chat 1"


def test_a_document_can_be_added_to_another_chat_without_uploading_it_again(app, chat, manual, monkeypatch):
    app.run().file_uploader[0].set_value(manual).run()
    first = app.workspace().chat
    button(app, "New chat").click().run()
    calls = []
    monkeypatch.setattr(FakeEmbedder, "embed_documents", lambda self, texts: calls.append(texts) or [])
    button(app, "Add").click().run()
    second = app.workspace().chat
    assert not app.exception and calls == []  # nothing was embedded again
    assert [d.doc_name for d in second.store.list_documents()] == ["manual.pdf"] and second.title == "Manual (2)"
    assert "Ready · 2 pages · 2 passages" in shown_outside_menus(app)
    chat.replies = ["24 months [1]."]
    assert ask(app, "What is the warranty period?")[-1]["answer"].cited[0].doc_name == "manual.pdf"
    next(b for b in app.button if b.key and b.key.startswith("remove-")).click().run()
    assert not second.store.list_documents() and first.store.list_documents()  # each chat has its own copy


def test_purevoice_turn_is_transcribed_answered_and_read_aloud(app, chat, manual, monkeypatch):
    app.run().file_uploader[0].set_value(manual).run()
    heard = []
    monkeypatch.setattr("voicerag.speech_to_text.Transcriber.transcribe", lambda self, audio: heard.append(audio) or "What is the warranty period?")
    app.get("button_group")[0].set_value("PureVoice").run()
    current = app.workspace().chat
    assert current.voice and not app.chat_input  # the voice bar takes the chat box's place

    chat.replies = ["The warranty period is 24 months [1]."]
    current.voice_turn = {"id": "turn-1", "audio": b"RIFF-fake"}
    app.run()
    assert not app.exception and heard == [b"RIFF-fake"]
    question, answer = current.messages[-2:]
    assert question["voice"] and question["content"] == "What is the warranty period?"
    result = current.voice_result
    assert result["id"] == "turn-1" and not result["halt"] and "24 months" in " ".join(result["say"]["parts"])
    assert current.autoplay is None  # PureVoice reads it, not the answer's own player
    assert "19 of 20 questions left" in usage(app)


def test_purevoice_says_when_nothing_was_heard_and_counts_nothing(app, chat, manual, monkeypatch):
    app.run().file_uploader[0].set_value(manual).run()
    monkeypatch.setattr("voicerag.speech_to_text.Transcriber.transcribe", lambda self, audio: "")
    app.get("button_group")[0].set_value("PureVoice").run()
    current = app.workspace().chat
    current.voice_turn = {"id": "turn-2", "audio": b"RIFF-quiet"}
    app.run()
    assert current.voice_result == {"id": "turn-2", "say": None, "note": "I couldn't make out any words. Please say it again.", "halt": False}
    assert current.messages == [] and "20 of 20 questions left" in usage(app)


def test_the_app_wide_limit_stops_every_visitor_without_numbers(app, chat, manual, monkeypatch):
    from voicerag.limits import APP_LIMIT_MESSAGE

    monkeypatch.setattr("voicerag.limits.AppBudget.exhausted", property(lambda self: True))
    app.run().file_uploader[0].set_value(manual).run()
    assert APP_LIMIT_MESSAGE in shown(app) and app.chat_input[0].disabled
    assert all(b.disabled for b in app.button if b.key and b.key.startswith("prompt-"))
    assert not any(ch.isdigit() for ch in APP_LIMIT_MESSAGE)  # never how much of the provider's quota is used


def test_about_page_does_not_promise_zero_tracking(app, chat):
    go(app, "about")
    text = shown(app)
    assert "VoiceRAG adds no analytics of its own" in text and "hosting platform may collect its own usage data" in text
