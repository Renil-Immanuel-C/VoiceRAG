"""VoiceRAG web UI. Run with:  streamlit run app.py"""

import logging
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).parent
if str(ROOT / "src") not in sys.path:  # lets the app run on hosts that only install requirements.txt
    sys.path.insert(0, str(ROOT / "src"))

import streamlit as st

from voicerag.citations import normalize_citations
from voicerag.config import Settings
from voicerag.conversation import answered_turns
from voicerag.display import answer_markdown, escape_markdown, match_color, match_strength, plural, shorten_middle
from voicerag.embeddings import EmbeddingError, make_embedder
from voicerag.generation import Answer, GenerationError
from voicerag.limits import RateLimit
from voicerag.llm import list_chat_models, make_generator
from voicerag.pdf_reader import NoExtractableTextError, PDFReadError
from voicerag.pipeline import ask_stream, index_pdf_bytes
from voicerag.providers import PROVIDER_ERRORS, provider_name
from voicerag.retrieval import RetrievedChunk, Retriever
from voicerag.speech_to_text import TranscriptionError, make_transcriber
from voicerag.text_to_speech import speech_parts
from voicerag.uploads import safe_filename
from voicerag.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
for noisy in ("httpx", "httpx2", "openai"):  # these log request URLs, and Cloudflare's contain the account ID
    logging.getLogger(noisy).setLevel(logging.WARNING)

st.set_page_config(page_title="VoiceRAG", page_icon=":material/graphic_eq:", layout="centered")  # ~730 px column: comfortable line length

# Visual layer (gradients, hover/focus states, state animations) lives in ui/theme.css;
# colours and fonts come from .streamlit/config.toml.
_BRAND = '<div class="vr-brand"><span class="vr-ico" aria-hidden="true">graphic_eq</span><span class="vr-name">VoiceRAG</span></div>'
st.html(f"<style>{(ROOT / 'ui' / 'theme.css').read_text(encoding='utf-8')}</style>")

SUGGESTIONS = [
    "What is this document about?",
    "Summarise the key points",
    "What challenges or limitations are mentioned?",
]


# ---- resources ----------------------------------------------------------------------
@dataclass
class Workspace:
    """Everything that belongs to one browser session. It exists only in memory."""

    store: VectorStore
    questions: RateLimit
    recordings: RateLimit
    # Uploads already dealt with: upload id -> document id ("" if it failed). Keeps a removed document removed.
    uploads: dict[str, str] = field(default_factory=dict)
    failed: dict[str, tuple[str, str]] = field(default_factory=dict)  # upload id -> (title, reason)


@st.cache_resource
def get_settings() -> Settings:
    return Settings.from_env()


@st.cache_resource(scope="session", on_release=lambda w: w.store.close(), show_spinner=False)
def get_workspace() -> Workspace:
    """Created per session and deleted, with its documents, when the visitor disconnects."""
    s = get_settings()
    return Workspace(
        VectorStore(s.embed_model), RateLimit(s.max_questions_per_hour), RateLimit(s.max_questions_per_hour)
    )


@st.cache_resource
def get_embedder():
    return make_embedder(get_settings())


@st.cache_resource
def get_transcriber():
    return make_transcriber(get_settings())


@st.cache_resource
def get_speech_player():
    ui = ROOT / "ui"
    buttons = "".join(
        f'<button type="button" id="{i}" aria-label="{label} answer audio" hidden>{label}</button>'
        for i, label in [("play", "Listen"), ("pause", "Pause"), ("resume", "Resume"), ("stop", "Stop")]
    )
    return st.components.v2.component(
        "speech_player",
        html=f'<div id="speech" role="group" aria-label="Read answer aloud">{buttons}'
        '<span id="bars" aria-hidden="true"><i></i><i></i><i></i></span><span id="status" role="status"></span></div>',
        css=(ui / "speech.css").read_text(encoding="utf-8"),
        js=(ui / "speech.js").read_text(encoding="utf-8"),
    )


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


settings, workspace = get_settings(), get_workspace()
store = workspace.store
configured = not settings.missing_keys()
EMBED_PROVIDER, LLM_PROVIDER = provider_name(settings.embed_base_url), provider_name(settings.llm_base_url)
st.session_state.setdefault("messages", [])
st.session_state.setdefault("uploader_version", 0)


def clear_chat() -> None:
    st.session_state.messages = []
    for key in ("suggestion", "transcript", "spoken", "autoplay"):  # a picked suggestion would be asked again
        st.session_state.pop(key, None)


def clear_everything() -> None:
    clear_chat()
    for d in store.list_documents():
        store.delete_document(d.doc_id)
    workspace.uploads.clear()
    workspace.failed.clear()
    st.session_state.uploader_version += 1  # a new widget key empties the uploader
    st.session_state.pop("scope", None)


# ---- sidebar: documents and settings ------------------------------------------------
def index_upload(f) -> None:
    name, short, doc_id = safe_filename(f.name), shorten_middle(f.name), ""
    with st.status(f"Indexing {escape_markdown(short)}", expanded=True) as status:
        bar = st.progress(0.0, text="Reading the text…")

        def progress(done: int, total: int) -> None:
            bar.progress(done / total, text=f"Indexed {done} of {total} passages")

        try:
            if len(store.list_documents()) >= settings.max_documents:
                raise PDFReadError(f"You can have up to {settings.max_documents} documents. Remove one first.")
            result = index_pdf_bytes(name, f.getvalue(), settings, get_embedder(), store, progress)
        except NoExtractableTextError:
            workspace.failed[f.file_id] = (short, "This PDF is a scan without a text layer. OCR isn't supported yet.")
        except (PDFReadError, EmbeddingError) as exc:
            workspace.failed[f.file_id] = (short, str(exc))
        else:
            doc_id = result.doc_id
            if not result.already_indexed:
                st.toast(f"{escape_markdown(short)} is ready", icon=":material/check_circle:")
            label = "Already indexed" if result.already_indexed else f"Indexed {plural(result.chunk_count, 'passage')}"
            status.update(label=label, state="complete", expanded=False)
        if f.file_id in workspace.failed:
            status.update(label="Couldn't index", state="error", expanded=False)
    workspace.uploads[f.file_id] = doc_id  # last, so an interrupted upload is indexed again


def handle_uploads(files) -> None:
    present = {f.file_id for f in files}
    for file_id in workspace.uploads.keys() - present:  # removed with the uploader's own x button
        doc_id = workspace.uploads.pop(file_id)
        workspace.failed.pop(file_id, None)
        if doc_id and doc_id not in workspace.uploads.values():
            store.delete_document(doc_id)
            st.session_state.pop("scope", None)
    for f in files:
        if f.file_id not in workspace.uploads:
            index_upload(f)
        if f.file_id in workspace.failed:
            title, reason = workspace.failed[f.file_id]
            st.error(escape_markdown(reason), title=escape_markdown(title))
            if st.button("Try again", key=f"retry-{f.file_id}", icon=":material/refresh:"):
                workspace.failed.pop(f.file_id)
                workspace.uploads.pop(f.file_id)
                st.rerun()


with st.sidebar:
    st.html(_BRAND)
    st.caption("Ask questions about your PDFs by typing or speaking.")

    st.subheader("Documents")
    uploaded = st.file_uploader(
        "Add PDFs", type="pdf", accept_multiple_files=True, label_visibility="collapsed", disabled=not configured,
        max_upload_size=settings.max_pdf_mb, key=f"uploads-{st.session_state.uploader_version}",
    )
    handle_uploads(uploaded or [])

    docs = store.list_documents()
    if not docs:
        st.caption("No documents yet.")
    for d in docs:
        short = shorten_middle(d.doc_name, 22)  # fits the sidebar on one line
        with st.container(border=True, key=f"doc-{d.doc_id}"):
            st.markdown(f"**{escape_markdown(short)}**", help=d.doc_name if short != d.doc_name else None)
            st.caption(f":green[:material/check_circle:] Ready · {plural(d.chunk_count, 'passage')}")
            with st.popover("Remove", icon=":material/delete:", type="tertiary", width="stretch"):
                st.write(f"Remove **{escape_markdown(short)}** and its indexed passages? Passages already quoted in the chat stay there until you clear it.")
                if st.button("Remove", key=f"remove-{d.doc_id}", type="primary", width="stretch"):
                    store.delete_document(d.doc_id)
                    st.session_state.pop("scope", None)
                    st.rerun()

    models = available_models()
    st.subheader("Voice")
    speak = st.toggle("Read answers aloud", value=False, help="Uses your browser's built-in voice. You can also press Listen under any answer.")
    st.caption("Speak a question with the microphone in the chat box." if docs else "Add a PDF to ask by voice.")

    with st.expander("Settings", icon=":material/tune:"):
        model = st.selectbox(
            "Answer model", models, index=models.index(settings.llm_model),
            help="The hosted model that writes answers. Each model has its own daily limit.",
        )
        top_k = st.slider(
            "Passages to read", 1, 10, settings.top_k,
            help="How many of the best-matching passages the model reads before answering (top-k). "
            "More can help with questions spanning several pages, but is slower.",
        )
        min_score = st.slider(
            "Minimum match", 0.0, 1.0, settings.min_score, 0.01,
            help="How closely a passage must match your question to be used (similarity). "
            "Passages that contain the question's exact terms are used too. If nothing matches, no answer is generated. "
            "The default was calibrated on one test corpus (see docs/EVALUATION.md). 0 keeps all top-k.",
        )
        scope = st.multiselect(
            "Search in", [d.doc_name for d in docs], key="scope", placeholder="All documents",
            help="Limit the search to specific documents. Empty means all of them.",
        )

with st.sidebar.expander("Privacy", icon=":material/shield:"):
    st.markdown(
        f"- **{EMBED_PROVIDER}** receives the text of your PDFs and your questions, to make them searchable.\n"
        f"- **{LLM_PROVIDER}** receives your questions, recent conversation, matching passages and voice recordings.\n"
        "- This app keeps your documents in memory only. They are deleted when you remove them or leave the page.\n\n"
        "Please don't upload confidential or personal documents."
    )

doc_ids = [d.doc_id for d in docs if d.doc_name in scope] or None


# ---- chat rendering -------------------------------------------------------------------
def match_label(p: RetrievedChunk) -> str:
    """Why a passage was used. Only semantic matches have a meaningful similarity score."""
    if p.match == "overview":
        return "Document overview"
    if p.match == "keyword":
        return ":violet[Keyword match]"
    return f":{match_color(p.score)}[{match_strength(p.score)}] `{p.score:.2f}`"


def speech_player(text: str, message_id: str, autoplay: bool) -> None:
    parts = speech_parts(text)
    if parts:
        lang = "" if settings.stt_language == "auto" else settings.stt_language
        get_speech_player()(
            key=f"speech-{message_id}",
            data={"id": message_id, "parts": parts, "lang": lang, "rate": 1.0, "autoplay": autoplay},
        )


def render_sources(answer: Answer) -> None:
    """Sources sit under the answer and come from stored metadata, never from model text."""
    if answer.cited:
        st.caption(":material/link: Sources")
        for p in answer.cited:
            n = answer.sources.index(p) + 1
            label = f"[{n}] {escape_markdown(shorten_middle(p.doc_name, 28))} · `page {p.page}` · {match_label(p)}"
            with st.expander(label, icon=":material/description:"):
                st.caption(f"From {escape_markdown(p.doc_name)}, page {p.page}")
                st.markdown(escape_markdown(p.text))
    others = [p for p in answer.sources if p not in answer.cited]
    if others:
        with st.expander(f"Other passages that were read ({len(others)})", icon=":material/more_horiz:"):
            for p in others:
                st.caption(f"{escape_markdown(shorten_middle(p.doc_name, 36))} · page {p.page} · {match_label(p)}")
                st.markdown(escape_markdown(p.text))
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


AVATARS = {"user": ":material/person:", "assistant": ":material/graphic_eq:"}


def render_message(msg: dict) -> None:
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        if msg["role"] == "user":
            if msg.get("voice"):
                st.caption(":material/mic: Spoken question")
            st.markdown(escape_markdown(msg["content"]))
            return
        st.markdown(answer_markdown(msg["content"]))
        if msg.get("answer"):
            render_sources(msg["answer"])
        st.caption(f":material/timer: {msg['answer'].latency_s:.1f} s · {msg['model']}")
        speech_player(msg["content"], msg["id"], autoplay=msg["id"] == st.session_state.get("autoplay"))


def stream_answer(question: str, history: list[dict]) -> Answer | None:
    """Stream one answer into the page with a live step timeline. Returns None on failure."""
    think = st.status(":shimmer[Working]", type="compact")
    box = st.empty()
    steps: list = []
    text, answer, thinking_seen = "", None, False

    def next_step(label: str) -> None:
        if steps:
            steps[-1].update(state="complete")
        with think:  # leaving a `with` block marks the container complete...
            steps.append(st.status(label, type="step"))
        think.update(label=f":shimmer[{label}]", state="running")  # ...so say it is still working

    try:
        retriever = Retriever(get_embedder(), store, top_k, min_score)
        generator = make_generator(settings, model)
        for kind, payload in ask_stream(question, retriever, generator, history, doc_ids):
            if kind == "status":
                next_step(payload)
            elif kind == "thinking" and not thinking_seen:
                thinking_seen = True
                next_step("Thinking it through")
            elif kind == "token":
                if not text:
                    next_step("Writing the answer")
                text += payload
                box.markdown(answer_markdown(normalize_citations(text)) + " ▌")
            elif kind == "done":
                answer = payload
    except (EmbeddingError, GenerationError) as exc:
        if steps:
            steps[-1].update(state="error")
        think.update(label="Something went wrong", state="error")
        box.error(f"{exc}", title="Couldn't answer")
        if isinstance(exc, GenerationError) and len(models) > 1:
            st.caption("Each answer model has its own limit, so another one in Settings may still work.")
        return None

    for s in steps:
        s.update(state="complete")
    think.update(label=f"Finished in {answer.latency_s:.1f} s", state="complete")
    box.markdown(answer_markdown(answer.text))
    return answer


# ---- main area ---------------------------------------------------------------------------
st.title("Ask your documents")
if not configured:
    st.warning(
        f"Set {', '.join(settings.missing_keys())}, then restart the app. The README explains where to get them.",
        title="Setup isn't finished", icon=":material/key:",
    )
st.caption(
    f"{plural(len(docs), 'document')} · answers by {model}" if docs else "Add a PDF in the sidebar to begin."
)

if not docs and not st.session_state.messages:
    with st.container(border=True):
        st.subheader("How it works")
        st.markdown(
            ":material/upload_file: **Add a PDF** in the sidebar (tap the arrow at the top left if it is hidden). "
            "Its text is split into passages and indexed for this session only.\n\n"
            ":material/chat: **Ask a question** by typing, or tap the microphone to speak.\n\n"
            ":material/fact_check: **Check the sources.** Answers cite the pages they came from, "
            "and the app says so when your documents don't have the answer."
        )

for i, msg in enumerate(st.session_state.messages):
    render_message(msg)
    following = st.session_state.messages[i + 1 : i + 2]
    if msg["role"] == "user" and (not following or following[0]["role"] == "user"):
        st.caption(":material/info: This question was stopped or failed before it was answered.")

if transcript := st.session_state.pop("transcript", None):
    st.session_state.chat = transcript  # puts the transcribed text in the chat box, where it can be edited
    st.info("This is what I heard. Edit it if needed, then send it.", icon=":material/mic:")

submission = st.chat_input(
    "Ask a question, or tap the microphone", accept_audio=True, disabled=not (docs and configured),
    submit_mode="stop", max_chars=1000, key="chat",
)

question = None
if submission:
    if submission.text.strip():
        question = submission.text.strip()
    elif submission.audio is not None:
        try:
            if not workspace.recordings.allow():
                raise TranscriptionError("You've reached the hourly limit for recordings. You can still type.")
            with st.spinner("Recording received. Transcribing your question…"):
                heard = get_transcriber().transcribe(submission.audio.getvalue())
        except TranscriptionError as exc:
            st.error(str(exc), title="Couldn't use the recording")
        else:
            if heard:
                st.session_state.transcript = heard[:1000]
                st.session_state.spoken = True
                st.rerun()
            st.warning("I couldn't hear any speech. Please try again, or type your question.", icon=":material/mic_off:")

if docs and not st.session_state.messages and not question:
    slot = st.empty()
    with slot.container(border=True):
        st.subheader("Ready when you are")
        st.caption(
            f"Searching {plural(len(docs), 'document')}. Pick an example, type a question, "
            "or use the microphone. Voice and search settings are in the sidebar."
        )
        picked = st.pills("Try asking", SUGGESTIONS, label_visibility="collapsed", key="suggestion")
    if picked:
        question = picked
        slot.empty()  # hide the suggestions before the first reply renders

if question and not workspace.questions.allow():
    st.warning(
        f"You've reached the limit of {settings.max_questions_per_hour} questions an hour. Please try again later.",
        icon=":material/hourglass:",
    )
elif question:
    history = answered_turns(st.session_state.messages)
    user_msg = {"role": "user", "content": question, "voice": st.session_state.pop("spoken", False)}
    st.session_state.messages.append(user_msg)
    render_message(user_msg)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        answer = stream_answer(question, history)
    if answer is not None:
        message_id = uuid.uuid4().hex
        st.session_state.messages.append(
            {"role": "assistant", "id": message_id, "content": answer.text, "answer": answer, "model": model}
        )
        st.session_state.autoplay = message_id if speak else None
        st.rerun()  # draw the finished answer in its permanent place, so its audio player is never rebuilt

# Drawn last so it reflects the messages added during this run (it still lands at the sidebar's end).
with st.sidebar:
    st.button(
        "Clear conversation", key="clear", icon=":material/delete_sweep:", on_click=clear_chat,
        width="stretch", disabled=not st.session_state.messages,
    )
    st.button(
        "Start over", key="clear-all", icon=":material/restart_alt:", on_click=clear_everything,
        help="Deletes all documents and the conversation.", width="stretch", disabled=not (docs or st.session_state.messages),
    )
