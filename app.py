"""VoiceRAG web UI. Run with:  streamlit run app.py"""

import logging

import ollama
import streamlit as st

from voicerag.config import Settings
from voicerag.display import answer_markdown, escape_markdown, match_strength, plural, shorten_middle
from voicerag.embeddings import EmbeddingError, OllamaEmbedder
from voicerag.generation import Answer, Generator, GenerationError
from voicerag.pdf_reader import NoExtractableTextError, PDFReadError
from voicerag.pipeline import ask_stream, index_pdf
from voicerag.retrieval import Retriever
from voicerag.speech_to_text import Transcriber, TranscriptionError
from voicerag.text_to_speech import SpeechSynthesisError, synthesize
from voicerag.uploads import delete_upload, save_upload
from voicerag.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

st.set_page_config(page_title="VoiceRAG", page_icon=":material/graphic_eq:", layout="centered")  # ~730 px column: comfortable line length

# Pressable controls answer instantly: a subtle scale on press with a strong ease-out.
# Scoped to elements that have a key= (Streamlit adds an st-key-* class), no private selectors.
st.html(
    """
<style>
[class*="st-key-"] button { transition: transform 160ms cubic-bezier(0.23, 1, 0.32, 1); }
[class*="st-key-"] button:active { transform: scale(0.97); }
/* Questions get a soft tint so they are easy to tell apart from answers. */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: var(--st-secondary-background-color, rgba(128,128,128,0.08));
  border-radius: 12px;
}
@media (prefers-reduced-motion: reduce) {
  [class*="st-key-"] button { transition: none; }
  [class*="st-key-"] button:active { transform: none; }
}
</style>
"""
)

SUGGESTIONS = [
    "What is this document about?",
    "Summarise the key points",
    "What challenges or limitations are mentioned?",
]


# ---- shared resources (created once per server process) -------------------------
@st.cache_resource
def get_settings() -> Settings:
    return Settings.from_env()


@st.cache_resource
def get_store() -> VectorStore:
    return VectorStore(get_settings().chroma_dir)


@st.cache_resource
def get_embedder() -> OllamaEmbedder:
    s = get_settings()
    return OllamaEmbedder(s.embed_model, s.ollama_host)


@st.cache_resource
def get_transcriber() -> Transcriber:
    s = get_settings()
    return Transcriber(s.stt_model, s.stt_device, s.stt_compute_type, s.stt_language)


def available_llms(default: str) -> tuple[list[str], bool]:
    """Chat-capable models installed in Ollama (embedding models excluded) and whether Ollama answered."""
    try:
        names = [m.model for m in ollama.Client(host=get_settings().ollama_host).list().models]
    except Exception:
        return [default], False
    names = [n for n in names if "embed" not in n]
    return (names if default in names else [default] + names), True


settings, store, embedder = get_settings(), get_store(), get_embedder()
st.session_state.setdefault("messages", [])
st.session_state.setdefault("processed_uploads", set())


def clear_chat() -> None:
    st.session_state.messages = []
    st.session_state.pop("suggestion", None)  # otherwise a picked suggestion would be asked again


# ---- sidebar: documents and settings ------------------------------------------------
def handle_uploads(files) -> None:
    for f in files:
        if f.file_id in st.session_state.processed_uploads:
            continue
        with st.status(f"Indexing {shorten_middle(f.name)}", expanded=True) as status:
            try:
                path = save_upload(f.name, f.getvalue(), settings.upload_dir)
                status.write("Reading, splitting and embedding the text…")
                result = index_pdf(path, settings, embedder, store)
                if result.already_indexed:
                    status.update(label="Already indexed", state="complete", expanded=False)
                else:
                    status.update(label=f"Indexed {plural(result.chunk_count, 'passage')}", state="complete", expanded=False)
                    st.toast(f"{shorten_middle(f.name)} is ready", icon=":material/check_circle:")
            except NoExtractableTextError:
                status.update(label="No text found", state="error")
                st.error("This PDF is a scan without a text layer. OCR isn't supported yet.", title=shorten_middle(f.name))
            except (PDFReadError, EmbeddingError) as exc:
                status.update(label="Couldn't index", state="error")
                st.error(str(exc), title=shorten_middle(f.name))
        st.session_state.processed_uploads.add(f.file_id)


with st.sidebar:
    st.header("VoiceRAG", icon=":material/graphic_eq:")
    st.caption("Private document Q&A. Everything runs on this computer.")

    st.subheader("Documents")
    uploaded = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True, label_visibility="collapsed")
    handle_uploads(uploaded or [])

    docs = store.list_documents()
    if not docs:
        st.caption("No documents yet.")
    for d in docs:
        short = shorten_middle(d.doc_name, 22)  # fits the sidebar on one line
        with st.container(border=True):
            st.markdown(f"**{escape_markdown(short)}**", help=d.doc_name if short != d.doc_name else None)
            st.caption(f":green[:material/check_circle:] Ready · {plural(d.chunk_count, 'passage')}")
            with st.popover("Remove", icon=":material/delete:", type="tertiary", width="stretch"):
                st.write(f"Remove **{escape_markdown(short)}** and its indexed passages?")
                if st.button("Remove", key=f"remove-{d.doc_id}", type="primary", width="stretch"):
                    store.delete_document(d.doc_id)
                    delete_upload(d.doc_id, settings.upload_dir)
                    st.session_state.pop("scope", None)
                    st.rerun()

    models, ollama_ok = available_llms(settings.llm_model)
    st.subheader("Voice")
    speak = st.toggle("Read answers aloud", value=False, help="Uses your computer's built-in voice.")
    st.caption("Speak a question with the microphone in the chat box." if docs else "Add a PDF to ask by voice.")

    with st.expander("Settings", icon=":material/tune:"):
        model = st.selectbox(
            "Answer model", models, index=models.index(settings.llm_model),
            help="The local model that writes answers. Larger models are slower but may be more thorough.",
        )
        top_k = st.slider(
            "Passages to read", 1, 10, settings.top_k,
            help="How many of the best-matching passages the model reads before answering (top-k). "
            "More can help with questions spanning several pages, but is slower.",
        )
        min_score = st.slider(
            "Minimum match", 0.0, 1.0, settings.min_score, 0.01,
            help="How closely a passage must match your question to be used (similarity). "
            "If nothing matches, no answer is generated. "
            "The default was calibrated on one test corpus (see docs/EVALUATION.md). 0 keeps all top-k.",
        )
        scope = st.multiselect(
            "Search in", [d.doc_name for d in docs], key="scope", placeholder="All documents",
            help="Limit the search to specific documents. Empty means all of them.",
        )

doc_ids = [d.doc_id for d in docs if d.doc_name in scope] or None


# ---- chat rendering -------------------------------------------------------------------
def render_sources(answer: Answer) -> None:
    """Sources sit under the answer and come from stored metadata, never from model text."""
    if answer.cited:
        st.caption(":material/link: Sources")
        for p in answer.cited:
            n = answer.sources.index(p) + 1
            label = f"[{n}] {escape_markdown(shorten_middle(p.doc_name, 28))} · page {p.page} · {match_strength(p.score)} {p.score:.2f}"
            with st.expander(label, icon=":material/description:"):
                st.caption(f"Similarity {p.score:.2f} · from {escape_markdown(p.doc_name)}")
                st.markdown(escape_markdown(p.text))
    others = [p for p in answer.sources if p not in answer.cited]
    if others:
        with st.expander(f"Other passages that were read ({len(others)})", icon=":material/more_horiz:"):
            for p in others:
                st.caption(f"{escape_markdown(shorten_middle(p.doc_name, 36))} · page {p.page} · similarity {p.score:.2f}")
                st.markdown(escape_markdown(p.text))
    notes = []
    if not answer.grounded and answer.sources:
        notes.append("the documents don't answer this")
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
        if msg.get("audio"):
            st.caption(":material/volume_up: Spoken answer")
            st.audio(msg["audio"], format="audio/wav")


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
        retriever = Retriever(embedder, store, top_k, min_score)
        generator = Generator(model, settings.ollama_host)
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
                box.markdown(answer_markdown(text) + " ▌")
            elif kind == "done":
                answer = payload
    except (EmbeddingError, GenerationError) as exc:
        if steps:
            steps[-1].update(state="error")
        think.update(label="Something went wrong", state="error")
        box.error(f"{exc}", title="Couldn't answer")
        st.caption("Check that Ollama is running: `ollama list` should work in a terminal.")
        return None

    for s in steps:
        s.update(state="complete")
    think.update(label=f"Finished in {answer.latency_s:.1f} s", state="complete")
    box.markdown(answer_markdown(answer.text))
    return answer


# ---- main area ---------------------------------------------------------------------------
st.title("Ask your documents")
if not ollama_ok:
    st.warning(
        f"Answers and search need Ollama at {settings.ollama_host}. Start it, then reload this page.",
        title="Ollama isn't reachable", icon=":material/cloud_off:",
    )
st.caption(
    f"{plural(len(docs), 'document')} · answers by {model}" if docs else "Add a PDF in the sidebar to begin."
)

if not docs and not st.session_state.messages:
    with st.container(border=True):
        st.subheader("How it works")
        st.markdown(
            ":material/upload_file: **Add a PDF** in the sidebar (tap the arrow at the top left if it is hidden). "
            "It's read and indexed on this computer.\n\n"
            ":material/chat: **Ask a question** by typing, or tap the microphone to speak.\n\n"
            ":material/fact_check: **Check the sources.** Every answer cites the pages it came from, "
            "and says so when your documents don't have the answer."
        )

for msg in st.session_state.messages:
    render_message(msg)

submission = st.chat_input(
    "Ask a question, or tap the microphone", accept_audio=True, disabled=not docs,
    submit_mode="stop", max_chars=1000, key="chat",
)

question, via_voice = None, False
if submission:
    text = submission.text if "text" in submission else ""
    audio = submission.audio if "audio" in submission else None
    if text:
        question = text
    elif audio is not None:
        try:
            with st.spinner("Recording received. Transcribing your question…"):
                question = get_transcriber().transcribe(audio.getvalue()) or None
        except TranscriptionError as exc:
            st.error(str(exc), title="Couldn't understand the recording")
        else:
            if question is None:
                st.toast("I couldn't hear any speech. Please try again.", icon=":material/mic_off:")
            via_voice = question is not None

if docs and not st.session_state.messages and not question:
    slot = st.empty()
    with slot.container(border=True):
        st.subheader("Ready when you are")
        st.caption(
            f"Searching {plural(len(docs), 'document')} on this computer. Pick an example, type a question, "
            "or use the microphone. Voice and search settings are in the sidebar."
        )
        picked = st.pills("Try asking", SUGGESTIONS, label_visibility="collapsed", key="suggestion")
    if picked:
        question = picked
        slot.empty()  # hide the suggestions before the first reply renders

if question:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    user_msg = {"role": "user", "content": question, "voice": via_voice}
    st.session_state.messages.append(user_msg)
    render_message(user_msg)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        answer = stream_answer(question, history)
        if answer is not None:
            render_sources(answer)
            audio_bytes = None
            if speak:
                try:
                    with st.spinner("Preparing the spoken answer…"):
                        audio_bytes = synthesize(answer.text, settings.tts_rate)
                    st.caption(":material/volume_up: Spoken answer")
                    st.audio(audio_bytes, format="audio/wav", autoplay=True)
                except SpeechSynthesisError as exc:
                    st.warning(f"Couldn't read the answer aloud: {exc}")
            st.session_state.messages.append(
                {"role": "assistant", "content": answer.text, "answer": answer, "audio": audio_bytes}
            )

# Drawn last so it reflects the messages added during this run (it still lands at the sidebar's end).
with st.sidebar:
    st.button(
        "Clear conversation", key="clear", icon=":material/delete_sweep:", on_click=clear_chat,
        width="stretch", disabled=not st.session_state.messages,
    )
