"""Chats are isolated from each other and from other sessions, and nothing outlives the session."""

import pytest

from voicerag.chunking import Chunk
from voicerag.config import Settings
from voicerag.workspace import MAX_TITLE_CHARS, Workspace


@pytest.fixture
def workspace():
    w = Workspace(Settings(embed_model="fake"))
    yield w
    w.close()


def fill(chat, text="secret"):
    fields = {f: "x" for f in Chunk.__dataclass_fields__}
    fields.update({k: 1 for k, f in Chunk.__dataclass_fields__.items() if "int" in str(f.type)})
    fields.update({k: text for k in ("text",) if k in fields})
    chat.store.add_chunks([Chunk(**fields)], [[1.0, 0.0]])


def test_at_most_five_chats(workspace):
    for _ in range(10):
        workspace.add()
    assert len(workspace.chats) == 5 and workspace.full
    assert len({c.store.name for c in workspace.chats.values()}) == 5


def test_a_search_in_one_chat_cannot_reach_another(workspace):
    fill(workspace.chat)
    workspace.add()
    assert workspace.chat.store.count() == 0 and workspace.chat.store.query([1.0, 0.0], 10) == []
    assert workspace.document_count() == 1


def test_deleting_chats(workspace):
    first = workspace.chat
    workspace.add()
    second = workspace.chat
    workspace.add()
    third = workspace.chat
    workspace.delete(second.id)
    assert workspace.chat is third  # deleting another chat doesn't move the visitor
    workspace.delete(third.id)
    assert workspace.chat is first
    workspace.delete(first.id)
    assert len(workspace.chats) == 1 and workspace.chat is not first
    workspace.delete("unknown")
    workspace.switch("unknown")
    assert len(workspace.chats) == 1


def test_new_chats_reuse_free_numbers_and_names_are_cleaned(workspace):
    first = workspace.chat
    workspace.add()
    workspace.delete(first.id)
    workspace.add()
    assert sorted(c.title for c in workspace.chats.values()) == ["Chat 1", "Chat 2"]
    workspace.rename(workspace.chat.id, "a\n b " + "x" * 100)
    assert workspace.chat.title.startswith("a b x") and len(workspace.chat.title) == MAX_TITLE_CHARS


def test_closing_deletes_every_collection():
    w = Workspace(Settings(embed_model="fake"))
    fill(w.chat)
    w.add()
    fill(w.chat)
    stores = [c.store for c in w.chats.values()]
    w.close()
    assert not w.chats
    for store in stores:
        with pytest.raises(Exception):
            store.count()


@pytest.mark.parametrize(
    ("text", "document", "title"),
    [
        ("motivation_letter.pdf", True, "Motivation Letter"),
        ("researchPaperReview.pdf", True, "Research Paper Review"),
        ("INVOICE_0042.pdf", True, "Invoice 0042"),
        ("NASA_mission_brief.pdf", True, "NASA Mission Brief"),
        ("scan_0012.pdf", True, ""),  # says nothing: the first question names the chat instead
        ("Document (3).pdf", True, ""),
        ("What is transfer learning, and when should it be used?", False, "Transfer Learning"),
        ("How many university credits do I need for the masters?", False, "University Credits"),
        ("Summarise my document.", False, ""),
    ],
)
def test_titles_come_from_the_content_without_a_model(text, document, title):
    from voicerag.workspace import title_from

    assert title_from(text, document=document) == title


def test_only_default_titles_are_replaced_and_names_stay_unique(workspace):
    first = workspace.chat
    workspace.name_after(first, "scan_0012.pdf", document=True)
    assert first.title == "Chat 1"
    workspace.name_after(first, "When does the lease end?")
    assert first.title == "Lease End"
    workspace.name_after(first, "motivation_letter.pdf", document=True)
    assert first.title == "Lease End"  # it has one already

    workspace.add()
    second = workspace.chat
    workspace.name_after(second, "lease_end.pdf", document=True)
    assert second.title == "Lease End (2)"

    workspace.add()
    third = workspace.chat
    workspace.rename(third.id, "My own name")
    workspace.rename(third.id, "Chat 9")  # chosen by the visitor, even if it looks like a default
    workspace.name_after(third, "motivation_letter.pdf", document=True)
    assert third.title == "Chat 9"
    assert len(" ".join(["word"] * 30)) > MAX_TITLE_CHARS
    workspace.add()
    workspace.name_after(workspace.chat, "_".join(["word"] * 30) + ".pdf", document=True)
    assert len(workspace.chat.title) <= MAX_TITLE_CHARS
