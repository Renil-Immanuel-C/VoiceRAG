"""What one browser session owns: up to five temporary chats and its question allowance. Memory only."""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass, field

from voicerag.config import Settings
from voicerag.limits import DailyAllowance, RateLimit
from voicerag.vector_store import VectorStore

logger = logging.getLogger(__name__)

MAX_TITLE_CHARS = 40
DEFAULT_TITLE = re.compile(r"Chat \d+")
# words that say nothing about a conversation's subject, at the start of a question or as a whole file name
_FILLER = frozenset(
    "a an the please can could would will you me my our this that these those is are was were do does did what whats what's "
    "how many much why when where who which tell give show explain summarise summarize describe find list about of in on for to "
    "i want know document documents pdf file".split()
)
_GENERIC_FILE = re.compile(r"(?:untitled|document|doc|file|scan|download|image|img|pdf|copy|new|final|v|\d)+", re.I)
_SMALL = frozenset("a about an and as at but by for in of on or the to with".split())
_VERBS = frozenset("am is are was were be do does did can could would will should shall may might must has have had".split())


def title_from(text: str, *, document: bool = False) -> str:
    """A short conversation title from a file name or a question, without asking a model. Empty if it says nothing.

    "motivation_letter.pdf" -> "Motivation Letter"; "What is transfer learning, and when?" -> "Transfer Learning".
    """
    if document:
        text = re.sub(r"\.pdf$", "", text.strip(), flags=re.I)
        text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", re.sub(r"[_\-.]+", " ", text))  # snake_case, kebab-case, camelCase
        if _GENERIC_FILE.fullmatch(re.sub(r"[\W_]+", "", text)):  # "scan_0012", "Document (3)"
            return ""
    else:
        text = re.split(r"[,;:?!.]", text.strip(), maxsplit=1)[0]  # the first clause
    words = re.findall(r"[\w'’&+#-]+", text)
    shouting = text.isupper()
    if not document:
        while words and words[0].lower() in _FILLER:
            words.pop(0)
        verb = next((i for i, w in enumerate(words) if i and w.lower() in _VERBS), len(words))
        words = words[:verb]  # "university credits do I need" -> "university credits"
        if not any(len(w) > 2 and w.lower() not in _FILLER for w in words):
            return ""
    title = ""
    for i, word in enumerate(words):
        word = word if word.isupper() and len(word) > 1 and not shouting else word.lower() if i and word.lower() in _SMALL else word[:1].upper() + (word[1:].lower() if shouting else word[1:])
        if len(f"{title} {word}".strip()) > MAX_TITLE_CHARS:
            break
        title = f"{title} {word}".strip()
    return title


@dataclass(frozen=True)
class FailedUpload:
    reason: str
    data: bytes | None = None  # kept only if trying the same file again can help


@dataclass
class Chat:
    """One conversation. Each has its own collection, so a search can't reach another chat's documents."""

    title: str
    store: VectorStore
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    messages: list[dict] = field(default_factory=list)
    failed: dict[str, FailedUpload] = field(default_factory=dict)  # by file name
    uploader_version: int = 0  # part of the upload widget's key
    scope: list[str] = field(default_factory=list)  # document names to search; empty means all
    transcript: str | None = None  # a transcribed question waiting to be edited
    spoken: bool = False
    queued: str | None = None  # a question to ask in the next run, from a suggestion or "Try again"
    wish: int | None = None  # a suggestion picked before there was a document
    draft: str | None = None  # the beginning of a question, for the visitor to complete
    focus: str = ""  # changes when the chat box should get the keyboard focus
    problem: str | None = None  # why the latest question has no answer
    autoplay: tuple[str, str] | None = None  # (answer id, token) to read aloud; see speech.js
    named: bool = False  # the visitor chose the title, so it is never replaced by one made from the content
    page_counts: dict[str, int] = field(default_factory=dict)  # all pages of each document, by doc_id, as read when it was added
    context: tuple[str, int] | None = None  # (answer id, citation number) shown in the source panel
    voice: bool = False  # PureVoice is on: spoken turns instead of the chat box
    voice_turn: dict | None = None  # {id, audio}: a spoken turn from ui/purevoice.js, handled in the next run
    voice_result: dict | None = None  # {id, say, note, halt}: what PureVoice does with that turn's answer

    def reset_uploader(self) -> None:
        """Empty the upload widget, which also frees the memory of the files in it. The documents stay."""
        self.uploader_version += 1  # a new key makes a new widget

    def clear_messages(self) -> None:
        self.messages = []
        self.transcript, self.spoken, self.autoplay = None, False, None
        self.queued = self.wish = self.draft = self.problem = self.context = self.voice_turn = self.voice_result = None


class Workspace:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.allowance = DailyAllowance(settings.questions_per_day)
        self.questions = RateLimit(settings.max_questions_per_hour)
        self.recordings = RateLimit(settings.max_questions_per_hour)
        self.chats: dict[str, Chat] = {}
        self.add()

    @property
    def chat(self) -> Chat:
        """The chat on screen."""
        return self.chats[self._active]

    @property
    def full(self) -> bool:
        return len(self.chats) >= self._settings.max_chats

    def document_count(self) -> int:
        """Across all chats: together they share the session's memory limit."""
        return sum(len(c.store.list_documents()) for c in self.chats.values())

    def add(self) -> None:
        """Open a new empty chat. Does nothing at the limit."""
        if self.full:
            return
        if self.chats:
            self.chat.reset_uploader()
        titles = {c.title for c in self.chats.values()}
        number = next(n for n in range(1, len(titles) + 2) if f"Chat {n}" not in titles)
        chat = Chat(f"Chat {number}", VectorStore(self._settings.embed_model))
        self.chats[chat.id] = chat
        self._active = chat.id

    def switch(self, chat_id: str) -> None:
        if chat_id in self.chats and chat_id != self._active:
            self.chat.reset_uploader()
            self._active = chat_id

    def rename(self, chat_id: str, title: str) -> None:
        title = " ".join(title.split())[:MAX_TITLE_CHARS]
        if title and chat_id in self.chats:
            self.chats[chat_id].title = title
            self.chats[chat_id].named = True

    def name_after(self, chat: Chat, text: str, *, document: bool = False) -> None:
        """Give a chat that still has its default title one made from its first document or question."""
        if chat.named or not DEFAULT_TITLE.fullmatch(chat.title):
            return
        title = title_from(text, document=document)
        if not title:
            return
        taken = {c.title for c in self.chats.values() if c is not chat}
        candidate, n = title, 2
        while candidate in taken:
            suffix = f" ({n})"
            candidate, n = title[: MAX_TITLE_CHARS - len(suffix)].rstrip() + suffix, n + 1
        chat.title = candidate

    def delete(self, chat_id: str) -> None:
        """Delete a chat with its documents. Another one takes its place on screen; there is always at least one."""
        if chat_id not in self.chats:
            return
        position = list(self.chats).index(chat_id)
        self.chats.pop(chat_id).store.close()
        if not self.chats:
            self.add()
        elif chat_id == self._active:
            self._active = list(self.chats)[min(position, len(self.chats) - 1)]

    def start_over(self) -> None:
        """Delete every chat and document. The question allowance stays as it is."""
        self.close()
        self.add()

    def close(self) -> None:
        for chat in self.chats.values():
            chat.store.close()
        logger.info("Deleted %d temporary chats", len(self.chats))
        self.chats.clear()
