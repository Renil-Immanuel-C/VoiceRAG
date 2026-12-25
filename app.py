"""VoiceRAG web UI. Run with:  streamlit run app.py"""

import base64
import html
import logging
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).parent
if str(ROOT / "src") not in sys.path:  # lets the app run on hosts that only install requirements.txt
    sys.path.insert(0, str(ROOT / "src"))

import streamlit as st

LOGO_FILE = ROOT / "static" / "logo.svg"
st.set_page_config(page_title="VoiceRAG", page_icon=str(LOGO_FILE), layout="centered")  # ~730 px column: comfortable line length


@st.cache_resource
def get_styles() -> str:
    """Colours and fonts come from .streamlit/config.toml. ui/theme.css adds the rest and draws the Lucide icons in ui/icons,
    which take the place of Streamlit's own: an `icon=":material/..."` below only marks where theme.css puts one."""
    icons = "".join(
        f'--i-{f.stem}:url("data:image/svg+xml,{quote(f.read_text(encoding="utf-8").strip())}");'
        for f in sorted((ROOT / "ui" / "icons").glob("*.svg"))
    )
    # the heading font comes along, because the loading screen is shown before the browser could fetch it
    font = base64.b64encode((ROOT / "static" / "fonts" / "manrope-latin-variable.woff2").read_bytes()).decode()
    face = f'@font-face{{font-family:"Manrope Now";font-weight:200 800;src:url(data:font/woff2;base64,{font}) format("woff2")}}'
    return f"<style>{face}:root{{{icons}}}{ui_file('theme.css')}</style>"


def ui_file(name: str) -> str:
    return (ROOT / "ui" / name).read_text(encoding="utf-8")


st.html(get_styles())

BARS = "<i></i>" * 5  # the logo: the same shape as logo.svg, from elements that theme.css moves (st.html removes inline SVG)
MOTTO = ("Your documents.", "Your answers.", "Your voice.")  # also in voicerag/about.py, which loads after the loading screen


def loading_screen() -> str:
    """Covers the page until it is complete. ui/composer.js then fades it out."""
    name = "".join(f'<span style="--n:{i}">{letter}</span>' for i, letter in enumerate("VoiceRAG"))
    motto = " ".join(f'<span style="--n:{i}">{part}</span>' for i, part in enumerate(MOTTO))
    return (
        f'<div class="vr-splash" role="status" aria-label="VoiceRAG is loading"><div class="vr-mark" aria-hidden="true">'
        f'<u></u><u></u><u></u><div class="vr-logo" style="--size:84px">{BARS}</div></div>'
        f'<b aria-hidden="true">{name}</b><p aria-hidden="true">{motto}</p></div>'
        # Streamlit builds it a second time when the chat box arrives: go on from where the first one was
        "<script>window.__voiceragSplash ??= performance.now();"
        'document.querySelector(".vr-splash")?.style.setProperty("--late", `${window.__voiceragSplash - performance.now()}ms`)</script>'
    )


splash = st.empty()
if "opened" not in st.session_state:
    splash.html(loading_screen(), unsafe_allow_javascript=True)
    time.sleep(0.05)  # lets the server send it before the work below keeps it busy

# These take a few seconds the first time, so they come after the loading screen.
from voicerag import about
from voicerag.citations import normalize_citations
from voicerag.config import Settings
from voicerag.conversation import answered_turns
from voicerag.display import answer_markdown, escape_markdown, match_color, match_strength, plural, shorten_middle
from voicerag.embeddings import EmbeddingError, make_embedder
from voicerag.generation import Answer, GenerationError
from voicerag.limits import APP_LIMIT_MESSAGE, AppBudget
from voicerag.llm import list_chat_models, make_generator
from voicerag.pdf_reader import NoExtractableTextError, PDFReadError
from voicerag.pipeline import ask_stream, index_pdf_bytes
from voicerag.providers import PROVIDER_ERRORS, provider_name
from voicerag.retrieval import RetrievedChunk, Retriever
from voicerag.speech_to_text import TranscriptionError, decode_turn, make_transcriber
from voicerag.text_to_speech import speech_parts
from voicerag.uploads import safe_filename
from voicerag.workspace import MAX_TITLE_CHARS, Chat, FailedUpload, Workspace

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
for noisy in ("httpx", "httpx2", "openai"):  # these log request URLs, and Cloudflare's contain the account ID
    logging.getLogger(noisy).setLevel(logging.WARNING)

BUSY = '<span class="vr-busy"></span>'  # while this is on the page, the logo shows that something is being processed

# Suggestions: (text, description, beginning of a question for the visitor to complete). Without the last one the text is asked.
PROMPTS = [
    ("Summarise my document.", "What it says, in short", None),
    ("Find the important points.", "Dates, amounts and decisions", None),
    ("Explain a specific section.", "Name a heading or a page", "Explain the section about "),
    ("Ask a question about my PDF.", "Type it or say it", ""),
]


def logo(size: int) -> str:
    state = " is-error" if chat.problem or chat.failed else ""
    return f'<div class="vr-logo{state}" style="--size:{size}px" aria-hidden="true">{BARS}</div>'


# ---- resources ----------------------------------------------------------------------
@st.cache_resource
def get_settings() -> Settings:
    return Settings.from_env()


@st.cache_resource(scope="session", on_release=lambda w: w.close(), show_spinner=False)
def get_workspace() -> Workspace:
    """Created per session and deleted, with its chats and documents, when the visitor disconnects."""
    return Workspace(get_settings())


@st.cache_resource
def get_embedder():
    return make_embedder(get_settings())


@st.cache_resource
def get_budget() -> AppBudget:
    """One for the whole app, shared by every visitor: the provider's free quota is one too (see AppBudget)."""
    return AppBudget(get_settings().llm_requests_per_day)


@st.cache_resource
def get_transcriber():
    return make_transcriber(get_settings(), get_budget())


# The scripts below run in the visitor's browser. Both speech components share one engine.
@st.cache_resource
def get_speech_player():
    """Listen, Pause, Resume, Stop and Copy under an answer."""
    buttons = "".join(
        f'<button type="button" id="{i}"{extra} hidden>{label}</button>'
        for i, label, extra in [
            ("play", "Listen", ' aria-label="Listen to this answer"'), ("pause", "Pause", ""), ("resume", "Resume", ""), ("stop", "Stop", "")
        ]
    )
    return st.components.v2.component(
        "speech_player",
        html=f'<div id="actions"><div id="speech" role="group" aria-label="Read answer aloud">{buttons}'
        '<span id="bars" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></span><span id="status" role="status"></span></div>'
        '<button type="button" id="copy" aria-label="Copy answer">Copy</button><span id="copied" role="status"></span></div>',
        css=ui_file("speech.css"),
        js=ui_file("speech_engine.js") + ui_file("speech.js"),
    )


@st.cache_resource
def get_voice_settings():
    return st.components.v2.component(
        "voice_settings",
        html='<div id="voice-settings"><div><label for="voice">Voice</label><select id="voice"></select></div>'
        '<div><label for="rate"><span>Speed</span><span id="rate-text"></span></label>'
        '<input id="rate" type="range" min="0.5" max="2" step="0.1"></div>'
        '<button type="button" id="preview">Preview</button><p id="note" role="status" hidden></p></div>',
        css=ui_file("speech_settings.css"),
        js=ui_file("speech_engine.js") + ui_file("speech_settings.js"),
    )


@st.cache_resource
def get_top_bar():
    """Part of the page itself (no shadow root), so that theme.css reaches the logo in it."""
    html = ui_file("top_bar.html").replace("LOGO", f'<span class="vr-logo" style="--size:24px">{BARS}</span>')
    return st.components.v2.component("top_bar", html=html, js=ui_file("theme_buttons.js") + ui_file("top_bar.js"), isolate_styles=False)


@st.cache_resource
def get_appearance():
    """The same theme switch as in the top bar, with words, for the Appearance panel."""
    buttons = "".join(
        f'<button type="button" data-theme="{name}" aria-label="{label}"><span>{text}</span></button>'
        for name, text, label in [("Light", "Light", "Light theme"), ("Dark", "Dark", "Dark theme"), ("System", "System", "Same theme as the device")]
    )
    return st.components.v2.component(
        "appearance", html=f'<div class="vr-themes vr-themes-wide" role="group" aria-label="Colour theme">{buttons}</div>',
        js=ui_file("theme_buttons.js") + "export default function ({ parentElement }) { themeButtons(parentElement) }", isolate_styles=False,
    )


@st.cache_resource
def get_purevoice():
    """PureVoice's control bar: listens for a spoken turn, then reads the answer aloud (ui/purevoice.js)."""
    buttons = "".join(
        f'<button type="button" id="{i}" hidden>{label}</button>'
        for i, label in [
            ("start", "Start"), ("send", "Send now"), ("pause", "Pause"), ("resume", "Resume"), ("interrupt", "Interrupt"), ("stop", "Stop")
        ]
    )
    return st.components.v2.component(
        "purevoice",
        html=f'<div id="pv" data-phase="ready" role="group" aria-label="PureVoice"><div id="orb" aria-hidden="true">{"<i></i>" * 5}</div>'
        '<div id="text"><b id="label" role="status">Ready</b><span id="hint"></span><span id="note" role="alert" hidden></span></div>'
        f'<div id="buttons">{buttons}</div></div>',
        css=ui_file("purevoice.css"),
        js=ui_file("speech_engine.js") + ui_file("purevoice.js"),
    )


@st.cache_resource
def get_usage_sync():
    return st.components.v2.component("usage_sync", js=ui_file("usage.js"))


@st.cache_resource
def get_composer_focus():
    return st.components.v2.component("composer_focus", js=ui_file("composer.js"))


@st.cache_data(ttl=600, show_spinner=False)
def fetch_chat_models() -> list[str]:
    return list_chat_models(get_settings())


def available_models() -> list[str]:
    default = get_settings().llm_model
    if not get_settings().llm_api_key:
        return [default]
    try:
        names = fetch_chat_models()
    except PROVIDER_ERRORS as exc:  # keep the default selectable; asking a question shows the reason
        logging.warning("Could not list chat models: %s", type(exc).__name__)
        return [default]
    return names if default in names else [default] + names


settings = get_settings()
if settings.missing_keys():  # keys saved after this server process first read them (hosted secrets): read them again, never remember "missing"
    get_settings.clear()
    settings = get_settings()
workspace = get_workspace()
allowance = workspace.allowance
chat = workspace.chat  # the chat on screen; everything below works on this one only
store = chat.store
chat_key = f"chat-{chat.id}"  # widgets that belong to a chat carry its id
SPEECH_LANG = "" if settings.stt_language == "auto" else settings.stt_language
configured = not settings.missing_keys()
PRIVACY_PAGES = {
    "Cloudflare": "https://developers.cloudflare.com/workers-ai/platform/data-usage/",
    "Groq": "https://console.groq.com/docs/your-data",
}
EMBED_PROVIDER, LLM_PROVIDER = provider_name(settings.embed_base_url), provider_name(settings.llm_base_url)
budget = get_budget()
can_ask = configured and allowance.remaining > 0 and not budget.exhausted

# ---- pages: the workspace, and two about the product. All three share the sidebar, the top bar and the session's chats, so
# going to one and back keeps the conversation. app.py draws them; the files in app_pages/ only give each its address.
PAGES = {
    "workspace": st.Page(ROOT / "app_pages" / "workspace.py", title="VoiceRAG", default=True),
    "privacy": st.Page(ROOT / "app_pages" / "privacy.py", title="Privacy & data · VoiceRAG", url_path="privacy"),
    "about": st.Page(ROOT / "app_pages" / "about.py", title="About VoiceRAG", url_path="about"),
}
current = st.navigation(list(PAGES.values()), position="hidden")
view = next((name for name, page in PAGES.items() if page.url_path == current.url_path), "workspace")
st.set_page_config(page_title=current.title)  # the first call's title would otherwise stay on every page
if st.session_state.pop("go-workspace", False) and view != "workspace":
    st.switch_page(PAGES["workspace"])  # a chat was opened or started from another page


def queue(question: str) -> None:
    """Ask this in the coming run, as if it had been typed."""
    chat.queued = question


def follow_suggestion(number: int) -> None:
    """Ask it, or put the beginning of a question in the chat box. Without a document, remember it until there is one
    (ui/composer.js opens the file dialog at the same moment)."""
    text, _, draft = PROMPTS[number]
    chat.wish = None
    if not store.count():
        chat.wish = number
    elif draft is None:
        queue(text)
    else:
        chat.draft, chat.focus = draft, uuid.uuid4().hex


def regenerate() -> None:
    """Ask the latest question again for a new answer. It counts as a new question."""
    answer, asked = chat.messages[-1], chat.messages[-2]
    if answer["role"] == "assistant" and asked["role"] == "user":
        del chat.messages[-2:]
        chat.queued, chat.spoken, chat.context = asked["content"], bool(asked.get("voice")), None


def open_citation() -> None:
    """A citation badge was clicked (ui/composer.js). Show that source, if the answer really cites it."""
    picked = st.session_state["composer-focus"].get("cite") or {}
    found = next((m for m in chat.messages if m.get("id") == picked.get("id") and m.get("answer")), None)
    number = picked.get("n")
    if found and type(number) is int and 0 < number <= len(found["answer"].sources) and found["answer"].sources[number - 1] in found["answer"].cited:
        chat.context = (found["id"], number)


def show_source(number: int | None) -> None:
    chat.context = (chat.context[0], number) if number and chat.context else None


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def retry_question() -> None:
    """Ask the last question again. It failed, so it has no answer that could be lost."""
    chat.queued, chat.problem = chat.messages.pop()["content"], None


def go_to_workspace() -> None:
    st.session_state["go-workspace"] = True  # a callback can't change the page; the run after it does (see PAGES)


def new_chat() -> None:
    workspace.add()
    go_to_workspace()


def open_chat(chat_id: str) -> None:
    workspace.switch(chat_id)
    go_to_workspace()


def switch_mode() -> None:
    """Document Chat or PureVoice, per chat."""
    chat.voice = st.session_state[f"mode-{chat.id}"] == "PureVoice"
    chat.voice_turn = None


def receive_turn() -> None:
    """PureVoice sent a spoken turn (ui/purevoice.js). The next run handles it, where its progress can be shown."""
    turn = decode_turn(st.session_state[f"purevoice-{chat.id}"].get("utterance"))  # None if it isn't a valid turn
    if turn:
        chat.voice_turn = {"id": turn[0], "audio": turn[1]}


def stop_voice_turn() -> None:
    """Stop in PureVoice. Like any button, it starts a new run, which ends the one that is writing the answer."""
    chat.voice_turn = None


def reusable_documents() -> list[tuple[Chat, object]]:
    """Documents of the other chats that this one doesn't have, each once, with a chat that holds it."""
    have = {d.doc_id for d in docs}
    found: dict[str, tuple] = {}
    for other in workspace.chats.values():
        if other is not chat:
            for d in other.store.list_documents():
                if d.doc_id not in have:
                    found.setdefault(d.doc_id, (other, d))
    return sorted(found.values(), key=lambda pair: pair[1].doc_name.lower())


def reuse_document(chat_id: str, doc_id: str) -> None:
    """Add another chat's document to this one from memory: it isn't uploaded, read or embedded again. The chats stay
    separate: each searches its own copy, and removing it from one leaves the other."""
    source = workspace.chats.get(chat_id)
    if not source or store.has_document(doc_id) or workspace.document_count() >= settings.max_documents:
        return
    if source.store.copy_document_to(doc_id, store):
        if doc_id in source.page_counts:
            chat.page_counts[doc_id] = source.page_counts[doc_id]
        name = next((d.doc_name for d in store.list_documents() if d.doc_id == doc_id), "")
        workspace.name_after(chat, name, document=True)


def toggle_read_aloud() -> None:
    """Switching on reads the latest answer straight away; switching off stops (see speech_settings.js)."""
    answers = [m["id"] for m in chat.messages if m["role"] == "assistant"]
    chat.autoplay = (answers[-1], uuid.uuid4().hex) if st.session_state.read_aloud and answers else None


# ---- sidebar: documents and settings ------------------------------------------------
def doc_size(d) -> list[str]:
    """Real figures only: the page count is known for documents added in this chat (not for one it already had)."""
    pages = chat.page_counts.get(d.doc_id)
    return [plural(pages, "page")] * bool(pages) + [plural(d.chunk_count, "passage")]


def rename_chat(chat_id: str) -> None:
    workspace.rename(chat_id, st.session_state[f"title-{chat_id}"])


def render_chats() -> None:
    st.button(
        "New chat", key="new-chat", icon=":material/add:", type="primary", width="stretch", on_click=new_chat,
        disabled=workspace.full,
        help=f"You can have up to {settings.max_chats} chats. Delete one first." if workspace.full
        else "Starts empty, with its own documents.",
    )
    st.subheader("Conversations")
    with st.container(gap="xxsmall"):
        for c in workspace.chats.values():
            active = c is chat
            with st.container(horizontal=True, gap="xxsmall", vertical_alignment="center"):
                st.button(
                    escape_markdown(shorten_middle(c.title, 24)), key=f"open-{c.id}", width="stretch",
                    icon=":material/chat_bubble:", type="secondary" if active else "tertiary",
                    on_click=open_chat, args=(c.id,), help="This chat is open" if active else None,
                )
                if active:
                    render_chat_menu()


def render_chat_menu() -> None:
    with st.popover("Chat options", icon=":material/more_horiz:", key=f"edit-{chat.id}"):
        st.text_input(
            "Chat name", value=chat.title, max_chars=MAX_TITLE_CHARS, key=f"title-{chat.id}",
            on_change=rename_chat, args=(chat.id,),
        )
        st.button(
            "Clear conversation", key="clear", icon=":material/delete_sweep:", on_click=chat.clear_messages,
            width="stretch", disabled=not chat.messages, help="Removes the messages and keeps the documents.",
        )
        st.button(
            "Delete chat", key=f"delete-{chat.id}", icon=":material/delete:", type="primary", width="stretch",
            on_click=workspace.delete, args=(chat.id,), help="Removes the messages and the documents.",
        )


def merge_usage() -> None:
    allowance.merge(st.session_state["usage-sync"].get("record"))


INDEX_STAGES = {
    "extracting": "Extracting text", "embedding": "Generating embeddings", "storing": "Building document index",
}


def index_upload(file_name: str, data: bytes) -> None:
    """Index one PDF. Each step appears when that work really starts (see index_pdf_bytes)."""
    name, short = safe_filename(file_name), escape_markdown(shorten_middle(file_name))
    with st.status(f"Adding {short}", expanded=True) as status:
        st.html(BUSY)
        steps = [st.status("Upload received", type="step", state="complete")]

        def next_step(stage: str) -> None:
            steps[-1].update(state="complete")
            with status:
                steps.append(st.status(INDEX_STAGES[stage], type="step"))
            status.update(label=f"Adding {short}", state="running", expanded=True)

        def progress(done: int, total: int) -> None:
            steps[-1].update(label=f"Generating embeddings · {done} of {plural(total, 'passage')}")

        reason, retryable = "", False
        try:
            if workspace.document_count() >= settings.max_documents:
                raise PDFReadError(
                    f"You can have up to {settings.max_documents} documents across all your chats. Remove one first."
                )
            result = index_pdf_bytes(name, data, settings, get_embedder(), store, progress, next_step)
        except NoExtractableTextError:
            reason = "This PDF has no text in it, so it's probably a scan or a photo. Scans aren't supported yet."
        except PDFReadError as exc:
            reason = str(exc)
        except EmbeddingError as exc:
            reason, retryable = str(exc), True
        if reason:
            chat.failed[file_name] = FailedUpload(reason, data if retryable else None)
            steps[-1].update(state="error")
            status.update(label=f"Couldn't add {short}", state="error")
            return
        steps[-1].update(state="complete")
        chat.failed.pop(file_name, None)
        status.update(label="Ready to answer", state="complete")
        if result.already_indexed:
            st.toast(f"{short} was already in this chat", icon=":material/check_circle:")
        else:
            chat.page_counts[result.doc_id] = result.page_count
            workspace.name_after(chat, file_name, document=True)
            st.toast(f"{short} is ready: {plural(result.page_count, 'page')}, {plural(result.chunk_count, 'passage')}", icon=":material/check_circle:")


def render_uploads() -> None:
    """The upload box and the files that couldn't be added. Documents that could are listed in the sidebar."""
    files = st.file_uploader(
        "Add PDFs", type="pdf", accept_multiple_files=True, label_visibility="collapsed", disabled=not configured,
        max_upload_size=settings.max_pdf_mb, key=f"uploads-{chat.id}-{chat.uploader_version}",
    )
    if files:
        chat.failed.clear()
        for f in files:
            index_upload(f.name, f.getvalue())
        chat.reset_uploader()  # last, so an interrupted upload is indexed again
        st.rerun()
    for file_name, failed in list(chat.failed.items()):
        st.error(escape_markdown(failed.reason), title=f"Couldn't add {escape_markdown(shorten_middle(file_name))}")
        with st.container(horizontal=True, gap="xsmall"):
            if failed.data and st.button("Try again", key=f"retry-{file_name}", icon=":material/refresh:"):
                index_upload(file_name, failed.data)
                st.rerun()
            st.button("Dismiss", key=f"dismiss-{file_name}", type="tertiary", on_click=chat.failed.pop, args=(file_name, None))


def render_reuse() -> None:
    """Add a document that another chat of this session already has, without uploading it again."""
    choices = reusable_documents()
    if not choices:
        return
    full = workspace.document_count() >= settings.max_documents
    with st.popover("Add existing document", icon=":material/library_add:", key=f"reuse-{chat.id}", width="stretch"):
        st.caption(
            "Documents from your other conversations. Adding one uses the copy already in memory: nothing is uploaded or "
            "processed again, and each conversation still searches only its own documents."
        )
        if full:
            st.caption(f"You have {settings.max_documents} documents, the most for one session. Remove one first.")
        for owner, d in choices:
            with st.container(horizontal=True, vertical_alignment="center", gap="small", key=f"reusable-{d.doc_id}"):
                with st.container(gap=None):
                    st.markdown(escape_markdown(shorten_middle(d.doc_name, 30)))
                    st.caption(f"{plural(d.chunk_count, 'passage')} · in {escape_markdown(shorten_middle(owner.title, 20))}")
                st.button("Add", key=f"reuse-{d.doc_id}", disabled=full, on_click=reuse_document, args=(owner.id, d.doc_id))


PAGE_TITLES = {"privacy": "Privacy & data", "about": "About VoiceRAG"}
get_top_bar()(key="top-bar", data={"title": PAGE_TITLES.get(view, chat.title), "chat": view == "workspace"})
if not configured:
    st.html('<span class="vr-setup"></span>')  # the top bar's status says that setup isn't finished
hero = st.empty()  # the empty state; the upload box is here until the chat has a document
docs = store.list_documents()
if docs and chat.wish is not None:
    follow_suggestion(chat.wish)
fresh = not docs and not chat.messages

with st.sidebar:
    motto = " ".join(f"<span>{part}</span>" for part in MOTTO)
    st.html(
        f'<div class="vr-brand">{logo(36)}<div><b>VoiceRAG</b><small>{motto}</small></div></div>'
    )
    render_chats()

    st.subheader("Documents")
    if not docs:
        st.caption("No documents yet.")
    for d in docs:
        short = shorten_middle(d.doc_name, 24)  # fits the sidebar on one line
        with st.container(horizontal=True, gap="xsmall", vertical_alignment="center", border=True, key=f"doc-{d.doc_id}"):
            with st.container(gap=None):
                st.markdown(escape_markdown(short), help=d.doc_name if short != d.doc_name else None)
                st.caption(" · ".join(["Ready", *doc_size(d)]))
            with st.popover("Remove document", icon=":material/close:", key=f"removal-{d.doc_id}"):
                st.write(f"Remove **{escape_markdown(short)}**? Passages already quoted in the chat stay there until you clear it.")
                if st.button("Remove", key=f"remove-{d.doc_id}", type="primary", width="stretch"):
                    store.delete_document(d.doc_id)
                    chat.page_counts.pop(d.doc_id, None)
                    st.rerun()
    if not fresh:
        render_uploads()
    render_reuse()

    models = available_models()
    st.subheader("Voice")
    speak = st.toggle(
        "Read answers aloud", key="read_aloud", on_change=toggle_read_aloud,
        help="Reads the latest answer and every new one. You can also press Listen under any answer.",
    )
    asking = bool(st.session_state.get(chat_key) or chat.queued)
    get_voice_settings()(key="voice-settings", data={"lang": SPEECH_LANG, "readAloud": speak, "asking": asking})

    st.subheader("Usage")
    with st.container(key="usage-low" if allowance.low else "usage"):
        st.progress(
            allowance.remaining / allowance.limit if allowance.limit else 0.0,
            text=f"{allowance.remaining} of {plural(allowance.limit, 'question')} left today",
        )

    st.subheader("Preferences")
    with st.container(key="voice-help").expander("Voice settings", icon=":material/record_voice_over:"):
        language = "detected automatically" if settings.stt_language == "auto" else f"set to `{settings.stt_language}`"
        st.markdown(
            "**Reading aloud.** Only voices installed on this device are offered. Browsers also have online voices, "
            "which would send every answer to the browser maker's speech service, so VoiceRAG leaves them out. "
            "To get more voices, add them in your device's settings. Only one answer is read at a time.\n\n"
            f"**Speaking a question.** Press the microphone in the chat box. {LLM_PROVIDER} transcribes the recording "
            f"(language {language}); it isn't stored. The text appears in the chat box for you to check before sending.\n\n"
            "**PureVoice.** Choose it above the chat box for a spoken conversation, one turn at a time: it listens, sends your "
            "question when you pause, reads the answer aloud, then listens again. It is turn-based, not real-time voice chat."
        )
    with st.container(key="settings").expander("Search settings", icon=":material/tune:"):
        model = st.selectbox(
            "Answer model", models, index=models.index(settings.llm_model),
            help="The hosted model that writes answers.",
        )
        top_k = st.slider(
            "Passages to read", 1, 10, settings.top_k,
            help="How many of the best-matching passages the model reads before answering (top-k). "
            "More can help with questions spanning several pages, but is slower. Summaries choose their own passages.",
        )
        min_score = st.slider(
            "Minimum match", 0.0, 1.0, settings.min_score, 0.01,
            help="How closely a passage must match your question to be used (similarity). "
            "Passages that contain the question's exact terms are used too. "
            "The default was calibrated on one test corpus (see docs/EVALUATION.md). 0 keeps all top-k.",
        )
        names = [d.doc_name for d in docs]
        scope_key = f"scope-{chat.id}"
        # Streamlit forgets a widget that leaves the page, so the choice is kept on the chat
        st.session_state[scope_key] = [n for n in st.session_state.get(scope_key, chat.scope) if n in names]
        scope = chat.scope = st.multiselect(
            "Search in", names, key=scope_key, placeholder="All documents",
            help="Limit the search to specific documents of this chat. Empty means all of them.",
        )

    with st.container(key="appearance").expander("Appearance", icon=":material/palette:"):
        get_appearance()(key="theme-choice")
        st.caption("Animations follow your device's reduced-motion setting.")

    st.subheader("About")
    with st.container(key="link-privacy"):
        st.page_link(PAGES["privacy"], label="Privacy & data", icon=":material/shield:", width="stretch")
    with st.container(key="link-about"):
        st.page_link(PAGES["about"], label="About VoiceRAG", icon=":material/info:", width="stretch")
    st.html(
        f'<p class="vr-credit">Made by <a href="{html.escape(about.PORTFOLIO_URL)}" target="_blank" rel="noopener noreferrer">'
        f'{html.escape(about.CREATOR)}<span class="vr-hidden"> (portfolio, opens in a new tab)</span></a></p>'
    )
    # these two have no visible part
    get_usage_sync()(key="usage-sync", data={"day": allowance.day, "used": allowance.used}, on_record_change=merge_usage)
    get_composer_focus()(key="composer-focus", data={
        "focus": chat.focus, "top": None if chat.messages or chat.queued or view != "workspace" else chat.id, "chat": chat.id,
        "pick": fresh and can_ask and view == "workspace", "picked": chat.wish is not None,
    }, on_cite_change=open_citation)

doc_ids = [d.doc_id for d in docs if d.doc_name in scope] or None


def finish() -> None:
    """The end of every page."""
    st.html('<span class="vr-end"></span>')  # ui/composer.js: the page is complete and the loading screen can go
    st.session_state.opened = True  # no loading screen for the rest of the visit


# ---- the Privacy & data and About pages ----------------------------------------------------------------------------------
def back_link() -> None:
    with st.container(key="back"):
        st.page_link(PAGES["workspace"], label="Back to workspace", icon=":material/arrow_back:")


def page_section(key: str, title: str, body: str) -> None:
    with st.container(key=f"page-{key}", gap="xsmall"):
        st.html(f'<h2 class="vr-section">{title}</h2>')
        st.markdown(body)


def faq(question: str, answer: str, *, open_: bool = False) -> str:
    """One question with its answer behind it. The answer opens with a small animation (theme.css); `answer` is trusted HTML."""
    return f'<details class="vr-faq"{" open" if open_ else ""}><summary>{question}</summary><div class="vr-faq-a"><p>{answer}</p></div></details>'


def faq_group(title: str, items: list[str]) -> str:
    return f'<section class="vr-faq-group" aria-label="{title}"><h2 class="vr-section">{title}</h2>{"".join(items)}</section>'


def render_privacy() -> None:
    back_link()
    st.html(
        '<header class="vr-page-head"><p>Privacy &amp; data</p><h1>What happens to <em>your data</em></h1>'
        "<span>Short answers about your documents, questions and recordings.</span></header>"
        '<ul class="vr-facts"><li>Kept in memory only</li><li>No account or trackers of its own</li><li>Keys stay on the server</li></ul>'
    )
    policies = " and ".join(
        f'<a href="{PRIVACY_PAGES[name]}" target="_blank" rel="noopener noreferrer">{name}\u2019s policy</a>'
        for name in (EMBED_PROVIDER, LLM_PROVIDER) if name in PRIVACY_PAGES
    )
    st.html(faq_group("Your data", [
        faq("Is my data saved?", "No. Documents and conversations live in the server's memory for your session only. "
            "Nothing is written to disk, and there is no database or account.", open_=True),
        faq("Is my PDF kept?", "The file isn't kept. Its text is split into passages that stay in memory until you remove the document, "
            "close the page or the server restarts."),
        faq("Who else receives my data?", f"Only the two AI services that do the work. <b>{EMBED_PROVIDER}</b> receives passage text and "
            f"questions to make them searchable. <b>{LLM_PROVIDER}</b> receives your question, the recent conversation, document names "
            "and the passages found, and recordings if you speak." + (f" Their data handling: {policies}." if policies else "")),
        faq("Is my voice recorded?", f"Only while you use the microphone, and only to transcribe it with <b>{LLM_PROVIDER}</b>. VoiceRAG "
            "doesn't keep it. PureVoice listens only while it is on, and your browser shows when the microphone is active."),
        faq("Is reading aloud sent anywhere?", "No. Your browser speaks with a voice installed on your device. Online voices that "
            "browsers sometimes offer are left out."),
        faq("Is anything tracked?", "VoiceRAG adds no analytics, advertising trackers or accounts of its own, and keeps no conversation database. "
            "Your browser stores only today's question count and your voice, speed and theme. The website that hosts the app "
            "(Streamlit Community Cloud) is outside VoiceRAG's control and may collect its own usage and diagnostic data."),
        faq("How do I delete my data?", "Remove a document, clear a conversation, or clear the session below. Closing the page ends the session too."),
    ]))
    st.html(faq_group("How it's built", [
        '<ol class="vr-flow" aria-label="How a question is answered"><li>PDF</li><li>Passages</li><li>Embeddings</li><li>Hybrid search</li>'
        "<li>Grounded answer</li><li>Citations</li><li>Voice</li></ol>",
        faq("How are answers produced?", "Search finds the best-matching passages, the answer is written only from them, and each statement "
            "cites its page. If the documents don't contain the answer, VoiceRAG says so instead of guessing."),
        faq("What about a harmful PDF?", "Uploads are checked for type, size, pages and passwords, and read in a separate, time-limited "
            "process. PDF text is treated as untrusted: HTML is never rendered, answers can't load images, and each conversation can "
            "only search its own documents."),
        faq("Are the API keys safe?", "Yes. They are kept on the server and never sent to your browser."),
        faq("Are there usage limits?", f"Yes: {plural(settings.questions_per_day, 'question')} a day for each visitor, and a daily cap for the "
            "whole app that protects the free services VoiceRAG runs on. It never switches to a paid service. Limits are kept in memory, "
            "so a restart resets them."),
        faq("How is it tested?", "Automated tests cover search, citations, limits, privacy and the interface. Search was measured on 66 "
            "questions, and request handling on 58 differently worded requests."),
    ]))
    with st.container(key="page-controls", gap="small"):
        st.html('<h2 class="vr-section">Delete your data now</h2>')
        st.caption("This can't be undone. Today's question count stays.")
        with st.container(horizontal=True, gap="small"):
            st.button(
                "Clear this conversation", key="privacy-clear", icon=":material/delete_sweep:", on_click=chat.clear_messages,
                disabled=not chat.messages, help="Removes this conversation's messages and keeps its documents.",
            )
            st.button(
                "Clear session", key="clear-all", icon=":material/restart_alt:", on_click=workspace.start_over,
                help="Deletes all conversations and documents.", disabled=not (docs or chat.messages or len(workspace.chats) > 1),
            )
    st.info("Please don't upload confidential or personal documents.", icon=":material/info:")


def render_about() -> None:
    back_link()
    motto = " ".join(f"<span>{html.escape(part)}</span>" for part in about.MOTTO)
    st.html(
        f'<header class="vr-about-hero"><div class="vr-mark"><u></u><u></u><u></u>{logo(64)}</div>'
        f'<p>About</p><h1>{about.NAME}</h1><strong class="vr-motto">{motto}</strong><span>{html.escape(about.DESCRIPTION)}</span></header>'
    )
    cards = "".join(f"<li><b>{html.escape(what)}</b><span>{html.escape(does)}</span></li>" for what, does in about.CAPABILITIES)
    st.html(f'<h2 class="vr-section">What it does</h2><ul class="vr-cards">{cards}</ul>')
    stack = about.technology(settings.llm_model, settings.rewrite_model, settings.stt_model, settings.embed_model)
    rows = "".join(f"<li><b>{html.escape(what)}</b><span>{html.escape(does)}</span></li>" for what, does in stack)
    st.html(f'<h2 class="vr-section">Built with</h2><ul class="vr-stack">{rows}</ul>')
    with st.container(key="page-approach", gap="xsmall"):
        st.html('<h2 class="vr-section">Privacy approach</h2>')
        st.markdown(
            "Documents and conversations are kept in memory only, for as long as your session lasts, and there is no database or "
            f"account, and VoiceRAG adds no analytics of its own. The hosting platform may collect its own usage data. {EMBED_PROVIDER} receives document text to make it searchable; {LLM_PROVIDER} receives questions, "
            "passages and recordings to answer and transcribe. Answers are read aloud by a voice on your own device."
        )
        with st.container(key="link-privacy-more"):
            st.page_link(PAGES["privacy"], label="Read Privacy & data", icon=":material/shield:")
    st.html(
        '<section class="vr-creator"><h2 class="vr-section">Creator</h2>'
        f"<p>VoiceRAG is designed and built by <b>{html.escape(about.CREATOR)}</b>.</p>"
        f'<a href="{html.escape(about.PORTFOLIO_URL)}" target="_blank" rel="noopener noreferrer">Visit my portfolio'
        '<span class="vr-hidden"> (opens in a new tab)</span></a></section>'
    )


if view != "workspace":
    (render_privacy if view == "privacy" else render_about)()
    finish()
    st.stop()


# ---- chat rendering -------------------------------------------------------------------
def match_label(p: RetrievedChunk) -> str:
    """Why a passage was used. Only semantic matches have a meaningful similarity score."""
    if p.match == "overview":
        return "Document overview"
    if p.match == "section":
        return "Requested part"
    if p.match == "keyword":
        return ":violet[Keyword match]"
    return f":{match_color(p.score)}[{match_strength(p.score)}] `{p.score:.2f}`"


def speech_player(text: str, message_id: str) -> None:
    parts = speech_parts(text)
    if parts:
        # the token lets the browser tell a new request to play from a redraw of the same one
        autoplay = chat.autoplay[1] if chat.autoplay and chat.autoplay[0] == message_id else None
        get_speech_player()(
            key=f"speech-{message_id}",
            data={"id": message_id, "parts": parts, "lang": SPEECH_LANG, "autoplay": autoplay, "copy": text},
        )


SHOWN_PAGES = 3  # page groups of a document shown before "View all sources"
MATCH_KINDS = {"overview": "Document overview", "section": "Requested part", "keyword": "Keyword match"}


def match_html(p: RetrievedChunk) -> str:
    """Why a passage was used. Only semantic matches have a meaningful similarity score."""
    if p.match in MATCH_KINDS:
        return f'<span class="vr-match">{MATCH_KINDS[p.match]}</span>'
    return f'<span class="vr-match is-{match_color(p.score)}">{match_strength(p.score)}</span> <code>{p.score:.2f}</code>'


def page_groups(numbered: list[tuple[int, RetrievedChunk]]) -> dict[str, dict[int, list]]:
    """Passages by document, then by page, in the order of their best-ranked passage."""
    groups: dict[str, dict[int, list]] = {}
    for n, p in sorted(numbered, key=lambda item: item[0]):
        groups.setdefault(p.doc_name, {}).setdefault(p.page, []).append((n, p))
    return groups


def group_html(page: int, items: list, numbered: bool) -> str:
    numbers = "".join(f"<i>{n}</i>" for n, _ in items) if numbered else ""
    passages = "".join(
        f'<blockquote><header>{f"<i>{n}</i>" if numbered else ""}{match_html(p)}</header><p>{html.escape(p.text)}</p></blockquote>'
        for n, p in items
    )
    label = f' aria-label="Citations {", ".join(str(n) for n, _ in items)}"' if numbered else ""
    return (
        f'<details class="vr-src-page"><summary><b>Page {page}</b><span>{plural(len(items), "passage")}</span>'
        f'<span class="vr-src-nums"{label}>{numbers}</span></summary>{passages}</details>'
    )


def sources_html(numbered: list[tuple[int, RetrievedChunk]], cited: bool) -> str:
    """Compact at first: per document, how many pages and passages, then its best pages. Every passage is still there,
    word for word from the stored chunks, never from model text."""
    out = []
    for doc_name, pages in page_groups(numbered).items():
        count = sum(len(items) for items in pages.values())
        groups = [group_html(page, items, cited) for page, items in pages.items()]
        shown, rest = groups[:SHOWN_PAGES], groups[SHOWN_PAGES:]
        more = (
            f'<details class="vr-src-more"><summary>View all sources · {plural(len(rest), "more page")}</summary>{"".join(rest)}</details>'
            if rest else ""
        )
        out.append(
            f'<div class="vr-src-doc"><p class="vr-src-name"><b>{html.escape(doc_name)}</b>'
            f'<span>{plural(len(pages), "page")} · {plural(count, "cited passage" if cited else "passage")}</span></p>'
            f'{"".join(shown)}{more}</div>'
        )
    return "".join(out)


def render_sources(answer: Answer) -> None:
    """Sources sit under the answer and come from stored metadata, never from model text."""
    numbered = [(answer.sources.index(p) + 1, p) for p in answer.cited]
    others = [(answer.sources.index(p) + 1, p) for p in answer.sources if p not in answer.cited]
    parts = []
    if numbered:
        parts.append(f'<p class="vr-sources">Sources</p>{sources_html(numbered, True)}')
    if others:
        parts.append(
            f'<details class="vr-src-others"><summary>Other passages that were read ({len(others)})</summary>'
            f"{sources_html(others, False)}</details>"
        )
    if parts:
        st.html(f'<section class="vr-src" aria-label="Sources">{"".join(parts)}</section>')
    notes = []
    if answer.refused and answer.sources:
        notes.append("the documents don't answer this")
    elif not answer.grounded and answer.sources:
        notes.append("this answer names no source, so check it against the passages above")
    if answer.invalid_citations:
        notes.append(f"removed invalid citations {answer.invalid_citations}")
    if answer.standalone_question:  # only set when a follow-up was actually rewritten
        notes.append(f"searched for “{escape_markdown(answer.standalone_question)}”")
    if notes:
        st.caption(" · ".join(notes))


AVATARS = {"user": ":material/person:", "assistant": str(LOGO_FILE)}  # theme.css hides the first: the bubble is enough


def meta(msg: dict, *parts: str) -> None:
    """The time (local to the visitor: composer.js converts it) and other details under a message."""
    when = ""
    if msg.get("at"):
        at = datetime.fromisoformat(msg["at"])
        when = f'<time class="vr-time" datetime="{msg["at"]}">{at:%H:%M} UTC</time>'
    marker = f' data-answer="{msg["id"]}"' if msg.get("id") else ""
    items = [when, *(html.escape(p) for p in parts if p)]
    st.html(f'<div class="vr-meta"{marker}>{" · ".join(i for i in items if i)}</div>')


def render_message(msg: dict) -> None:
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        if msg["role"] == "user":
            if msg.get("voice"):
                with st.container(key=f"spoken-{id(msg)}"):
                    st.caption(":material/mic: Spoken question")
            st.markdown(escape_markdown(msg["content"]))
            if msg.get("at"):
                meta(msg)
            return
        if msg is chat.messages[-1]:
            st.html(f'<div class="vr-live">{logo(30)}</div>')
            st.empty()  # where the progress line was: the finished text then replaces the streamed text without a flicker
        st.markdown(answer_markdown(msg["content"]))
        with st.container(horizontal=True, gap="small", vertical_alignment="center", key=f"actions-{msg['id']}"):
            speech_player(msg["content"], msg["id"])
            if msg is chat.messages[-1] and msg.get("answer"):
                st.button(
                    "Regenerate", key="regenerate", icon=":material/refresh:", type="tertiary", on_click=regenerate,
                    disabled=not can_ask, help="Asks the same question again. It counts as a new question.",
                )
        if msg.get("answer"):
            with st.container(key=f"sources-{msg['id']}", gap="xsmall"):
                render_sources(msg["answer"])
        answer = msg["answer"]
        basis = answer.note if answer.note and answer.grounded else ""
        meta(msg, basis, f"{answer.latency_s:.1f} s", msg["model"].rpartition("/")[2])


def stream_answer(question: str, history: list[dict]) -> Answer | None:
    """Stream one answer into the page. Each step appears when it really starts. Returns None on failure."""
    st.html(f'<div class="vr-live vr-answering">{logo(30)}</div>')
    think = st.status(":shimmer[Working]", type="compact")
    box = st.empty()
    steps: list = []
    text, answer, thinking_seen, drawn = "", None, False, 0.0

    def next_step(label: str) -> None:
        if steps:
            steps[-1].update(state="complete")
        with think:  # leaving a `with` block marks the container complete...
            steps.append(st.status(label, type="step"))
        think.update(label=f":shimmer[{label}]", state="running")  # ...so say it is still working

    next_step("Question received")
    box.html('<div class="vr-skeleton" aria-hidden="true"><i></i><i></i><i></i></div>')  # where the answer will be written
    try:
        retriever = Retriever(get_embedder(), store, top_k, min_score)
        generator = make_generator(settings, model, budget)
        for kind, payload in ask_stream(question, retriever, generator, history, doc_ids):
            if kind == "status":
                next_step(payload)
            elif kind == "thinking" and not thinking_seen:
                thinking_seen = True
                next_step("Thinking it through")
            elif kind == "token":
                if not text:
                    next_step("Generating the answer")
                text += payload
                if time.monotonic() - drawn >= 0.05:  # models can send hundreds of pieces a second; more redraws only slow the browser
                    box.markdown(answer_markdown(normalize_citations(text)) + " ▌")
                    drawn = time.monotonic()
            elif kind == "done":
                answer = payload
    except (EmbeddingError, GenerationError) as exc:
        chat.problem = str(exc)
        if isinstance(exc, GenerationError) and len(models) > 1:
            chat.problem += " Another answer model under Search settings may still work."
    except Exception as exc:  # the type only: messages can contain document text
        logging.error("Answering failed: %s", type(exc).__name__)
        chat.problem = "Something went wrong while searching your documents. Please try again."
    if answer is None:
        box.empty()
        steps[-1].update(state="error")
        think.update(label="Something went wrong", state="error")
        return None

    for s in steps:
        s.update(state="complete")
    think.update(label=f"Answer ready in {answer.latency_s:.1f} s", state="complete")
    box.markdown(answer_markdown(answer.text))
    return answer


# ---- main area ---------------------------------------------------------------------------
def render_empty_state() -> None:
    st.html(
        f'<div class="vr-hero"><div class="vr-mark"><u></u><u></u><u></u>{logo(72)}</div>'
        '<h1><span style="--n:0">Your</span> <span style="--n:1">documents,</span> <em style="--n:2">understood.</em></h1>'
        "<p>Ask questions, explore ideas, and find answers hidden in your PDFs.</p></div>"
    )
    if not configured:
        st.warning(
            f"Set {', '.join(settings.missing_keys())}, then restart the app. The README explains where to get them.",
            title="Setup isn't finished", icon=":material/key:",
        )
    if docs:
        cards = "".join(
            f'<li><b>{html.escape(shorten_middle(d.doc_name, 48))}</b><span>{" · ".join(doc_size(d))} · Indexed</span></li>' for d in docs
        )
        st.html(f'<section class="vr-ready" aria-label="Documents in this conversation"><p>Ready to answer</p><ul>{cards}</ul></section>')
    else:
        render_uploads()
    for pair in (PROMPTS[:2], PROMPTS[2:]):
        for column, prompt in zip(st.columns(2, gap="small"), pair):
            number = PROMPTS.index(prompt)
            column.button(
                f"{prompt[0]} :small[{prompt[1]}]", key=f"prompt-{number}", icon=":material/description:", width="stretch",
                disabled=not can_ask, on_click=follow_suggestion, args=(number,),
            )
    if docs:
        note = "Answers cite the pages they come from. If your documents don't have the answer, the app says so."
    elif chat.wish is not None:
        note = f"Choose a PDF, and this comes next: **{PROMPTS[chat.wish][0]}**"
    else:
        note = "Add a PDF to begin. It's kept in memory only and deleted when you leave."
    st.caption(note, text_alignment="center")


if not chat.messages and not chat.queued and not st.session_state.get(chat_key):
    with hero.container():
        render_empty_state()

for i, msg in enumerate(chat.messages):
    render_message(msg)
    following = chat.messages[i + 1 : i + 2]
    if msg["role"] == "user" and (not following or following[0]["role"] == "user"):
        if chat.problem and not following and not chat.queued:
            st.error(escape_markdown(chat.problem), title="Couldn't answer")
            st.button("Try again", key="retry-question", icon=":material/refresh:", on_click=retry_question)
        else:
            st.caption(":material/info: This question was stopped or failed before it was answered.")



def render_context() -> None:
    """The source panel: one cited passage at a time, from stored metadata only. theme.css places it at the side, or at the
    bottom on phones. Only the passages the answer cites are shown here; the rest stay in "Other passages" below it."""
    found = next((m for m in chat.messages if chat.context and m.get("id") == chat.context[0] and m.get("answer")), None)
    if not found:
        return
    answer = found["answer"]
    numbers = [answer.sources.index(p) + 1 for p in answer.cited]
    number = chat.context[1]
    if number not in numbers:
        return
    p = answer.sources[number - 1]
    position = numbers.index(number)
    with st.container(key="context-panel", gap="small"):
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.html(f'<h2 class="vr-panel-title">Source [{number}]<small>{position + 1} of {len(numbers)} cited</small></h2>')
            st.button("Close source", key="context-close", icon=":material/close:", type="tertiary", on_click=show_source, args=(None,))
        st.markdown(f"**{escape_markdown(p.doc_name)}** · `page {p.page}`")
        st.caption(match_label(p) + (" · how closely it matches the question" if p.match not in ("overview", "section", "keyword") else ""))
        with st.container(key="context-text"):
            st.markdown(escape_markdown(p.text))
        with st.container(horizontal=True, gap="small"):
            before = numbers[position - 1] if position else None
            after = numbers[position + 1] if position + 1 < len(numbers) else None
            st.button("Previous", key="context-prev", icon=":material/arrow_back:", disabled=before is None, on_click=show_source, args=(before,), width="stretch")
            st.button("Next", key="context-next", icon=":material/arrow_forward:", disabled=after is None, on_click=show_source, args=(after,), width="stretch")


render_context()

if chat.transcript:
    st.session_state[chat_key] = chat.transcript  # puts the transcribed text in the chat box, where it can be edited
    chat.transcript = None
    st.info("This is what I heard. Edit it if needed, then send it.", icon=":material/mic:")
elif chat.draft is not None:
    st.session_state[chat_key], chat.draft = chat.draft, None

if budget.exhausted:
    st.warning(APP_LIMIT_MESSAGE, title="Back tomorrow", icon=":material/hourglass_empty:")
elif not allowance.remaining:
    st.warning(
        f"You've reached today's question allowance. Your allowance resets at midnight UTC, in {allowance.resets_in()}.",
        title="No questions left today", icon=":material/hourglass_empty:",
    )
elif allowance.low:
    st.warning(
        f"You've used {allowance.used} of your {plural(allowance.limit, 'question')} today. "
        f"You have {plural(allowance.remaining, 'question')} left, shared by all your conversations.",
        icon=":material/hourglass_bottom:",
    )

voice_turn, chat.voice_turn = chat.voice_turn, None
voice_mode = chat.voice and bool(docs) and configured
if docs and configured:
    mode_key = f"mode-{chat.id}"
    st.session_state[mode_key] = "PureVoice" if chat.voice else "Document Chat"  # kept on the chat, like its search scope
    st.bottom.segmented_control(
        "Mode", ["Document Chat", "PureVoice"], key=mode_key, required=True, on_change=switch_mode, label_visibility="collapsed",
        help="PureVoice: a spoken conversation about your documents, one turn at a time. Answers are read aloud.",
    )
submission = None
if voice_mode:
    with st.bottom:
        get_purevoice()(
            key=f"purevoice-{chat.id}",
            data={
                "busy": voice_turn is not None, "result": chat.voice_result,
                "blocked": "" if can_ask else "No questions can be asked right now (see the message above).",
            },
            on_utterance_change=receive_turn, on_stop_change=stop_voice_turn,
        )
else:
    submission = st.chat_input(
        "Ask about your documents" if docs else "Add a PDF first, then ask here", accept_audio=True, submit_mode="disable", max_chars=1000,
        key=chat_key, disabled=not (docs and can_ask),
    )

question, chat.queued = chat.queued, None
voice_reply = None  # what PureVoice does once this turn is handled
if voice_turn:
    voice_reply = {"id": voice_turn["id"], "say": None, "note": "", "halt": False}
    try:
        if not can_ask:
            raise TranscriptionError(APP_LIMIT_MESSAGE if budget.exhausted else "You have no questions left today.")
        if not workspace.recordings.allow():
            raise TranscriptionError(f"You've reached the limit of {settings.max_questions_per_hour} recordings an hour. You can still type.")
        with st.spinner("Transcribing what you said…"):
            st.html(BUSY)
            heard = get_transcriber().transcribe(voice_turn["audio"])
    except TranscriptionError as exc:
        voice_reply.update(note=str(exc), halt=True)
    else:
        if heard:
            question, chat.spoken = heard[:1000], True
        else:
            voice_reply["note"] = "I couldn't make out any words. Please say it again."
    if not question:
        chat.voice_result = voice_reply
        st.rerun()
if submission:
    if submission.text.strip():
        question = submission.text.strip()
    elif submission.audio is not None:
        try:
            if not allowance.remaining:
                raise TranscriptionError("You have no questions left today.")
            if not workspace.recordings.allow():
                raise TranscriptionError("You've reached the hourly limit for recordings. You can still type.")
            with st.spinner("Recording received. Transcribing your question…"):
                st.html(BUSY)
                heard = get_transcriber().transcribe(submission.audio.getvalue())
        except TranscriptionError as exc:
            st.error(str(exc), title="Couldn't use the recording")
        else:
            if heard:
                chat.transcript, chat.spoken = heard[:1000], True
                st.rerun()
            st.warning("I couldn't hear any speech. Please try again, or type your question.", icon=":material/mic_off:")

blocked = ""
if question and budget.exhausted:
    blocked = APP_LIMIT_MESSAGE  # already shown above the chat box
elif question and not workspace.questions.allow():
    blocked = f"You've reached the limit of {settings.max_questions_per_hour} questions an hour. Please try again later."
    st.warning(blocked, icon=":material/hourglass:")
elif question and not allowance.spend():  # nothing is sent to any service once the allowance is used up
    blocked = "You've reached today's question allowance. Your allowance resets at midnight UTC."
if blocked and voice_reply:
    chat.voice_result = {**voice_reply, "note": blocked, "halt": True}
    st.rerun()
elif question and not blocked:
    history = answered_turns(chat.messages)
    user_msg = {"role": "user", "content": question, "voice": chat.spoken, "at": now()}
    chat.spoken, chat.problem, chat.context = False, None, None
    chat.messages.append(user_msg)  # first, so it stays in the chat if the visitor stops here
    workspace.name_after(chat, question)
    hero.empty()
    # Like any button, this ends the current run and starts a new one, which draws the chat without the unfinished answer.
    # The chat box has its own Stop, but only for typed questions, and it leaves the page as it was, half-written.
    if not voice_mode:  # PureVoice has its own Stop
        st.bottom.button("Stop answering", key="stop-answer")  # theme.css puts it where the send button is
    render_message(user_msg)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        answer = stream_answer(question, history)
    if answer is None:
        allowance.refund()  # a service failed, which isn't the visitor's fault
        if voice_reply:
            voice_reply["note"] = chat.problem or "I couldn't answer that."
    else:
        message_id = uuid.uuid4().hex
        chat.messages.append(
            {"role": "assistant", "id": message_id, "content": answer.text, "answer": answer, "model": model, "at": now()}
        )
        chat.autoplay = (message_id, message_id) if speak and not voice_mode else None
        if voice_reply:
            voice_reply["say"] = {"parts": speech_parts(answer.text), "lang": SPEECH_LANG}
    if voice_reply:
        chat.voice_result = voice_reply
    st.rerun()  # draw the result in its permanent place, so an answer's audio player is never rebuilt

finish()
