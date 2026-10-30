"""VoiceRAG web UI. Run with:  streamlit run app.py"""

import hashlib
import logging

import ollama
import streamlit as st

from voicerag.config import Settings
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

st.set_page_config(page_title="VoiceRAG", page_icon="🎙️", layout="wide")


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


def available_llms(default: str) -> list[str]:
    """Chat-capable models installed in Ollama (embedding models excluded)."""
    try:
        names = [m.model for m in ollama.Client(host=get_settings().ollama_host).list().models]
    except Exception:
        return [default]
    names = [n for n in names if "embed" not in n]
    return names if default in names else [default] + names


settings, store, embedder = get_settings(), get_store(), get_embedder()
st.session_state.setdefault("messages", [])
st.session_state.setdefault("processed_uploads", set())


# ---- sidebar: documents + retrieval settings --------------------------------------
def handle_uploads(files) -> None:
    for f in files:
        if f.file_id in st.session_state.processed_uploads:
            continue
        with st.sidebar.status(f"Indexing {f.name}…", expanded=True) as status:
            try:
                path = save_upload(f.name, f.getvalue(), settings.upload_dir)
                status.write("Extracting, chunking and embedding…")
                result = index_pdf(path, settings, embedder, store)
                if result.already_indexed:
                    status.update(label=f"{f.name}: already indexed", state="complete")
                else:
                    status.update(label=f"{f.name}: {result.chunk_count} chunks indexed", state="complete")
            except NoExtractableTextError:
                status.update(label=f"{f.name}: scanned PDF (no text)", state="error")
                st.sidebar.error("This PDF has no text layer. OCR is not supported yet.")
            except (PDFReadError, EmbeddingError) as exc:
                status.update(label=f"{f.name}: failed", state="error")
                st.sidebar.error(str(exc))
        st.session_state.processed_uploads.add(f.file_id)


with st.sidebar:
    st.title("🎙️ VoiceRAG")
    st.caption("Ask questions about your PDFs. Everything runs locally.")
    st.subheader("Documents")
    uploaded = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True, label_visibility="collapsed")
handle_uploads(uploaded or [])

docs = store.list_documents()
with st.sidebar:
    if not docs:
        st.info("No documents yet. Upload a PDF to begin.")
    for d in docs:
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"**{d.doc_name}**  \n<small>{d.chunk_count} chunks</small>", unsafe_allow_html=True)
        if c2.button("🗑", key=f"del-{d.doc_id}", help=f"Remove {d.doc_name}"):
            store.delete_document(d.doc_id)
            delete_upload(d.doc_id, settings.upload_dir)
            st.rerun()

    st.divider()
    st.subheader("Settings")
    models = available_llms(settings.llm_model)
    model = st.selectbox("Answer model", models, index=models.index(settings.llm_model))
    top_k = st.slider("Passages to retrieve (top-k)", 1, 10, settings.top_k)
    min_score = st.slider(
        "Min. similarity", 0.0, 1.0, settings.min_score, 0.01,
        help="Passages scoring below this are dropped; if none remain, no answer is generated. "
        "Default calibrated on one test corpus (see docs/EVALUATION.md). 0 = keep all top-k.",
    )
    scope = st.multiselect("Search in", [d.doc_name for d in docs], placeholder="All documents")

    st.divider()
    st.subheader("Voice")
    speak = st.toggle("Read answers aloud", value=False)
    recording = st.audio_input("Ask by voice", disabled=not docs)

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

doc_ids = [d.doc_id for d in docs if d.doc_name in scope] or None


def transcribe_new_recording(recording) -> str | None:
    """Transcribe a recording once. Streamlit re-runs on every click, so remember
    which audio we already handled (by content hash) to avoid asking twice."""
    if recording is None:
        return None
    data = recording.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    if digest == st.session_state.get("last_audio"):
        return None
    st.session_state.last_audio = digest
    try:
        with st.sidebar, st.spinner("Transcribing… (first use loads the speech model)"):
            text = get_transcriber().transcribe(data)
    except TranscriptionError as exc:
        st.sidebar.error(str(exc))
        return None
    if not text:
        st.sidebar.warning("I couldn't hear any speech. Please try again.")
        return None
    return text


# ---- chat ---------------------------------------------------------------------------
def render_sources(answer: Answer) -> None:
    """Sources live below the answer, visually separate from it."""
    if answer.cited:
        st.caption("**Sources cited**")
        for p in answer.cited:
            n = answer.sources.index(p) + 1
            with st.expander(f"[{n}] {p.doc_name} · page {p.page} · similarity {p.score:.2f}"):
                st.write(p.text)
    others = [p for p in answer.sources if p not in answer.cited]
    if others:
        with st.expander(f"Other retrieved passages ({len(others)}) — not cited"):
            for p in others:
                st.markdown(f"**{p.doc_name} · page {p.page} · {p.score:.2f}**")
                st.write(p.text)
    notes = [f"{answer.latency_s:.1f}s"]
    if not answer.grounded:
        notes.append("no supporting evidence found")
    if answer.invalid_citations:
        notes.append(f"removed invalid citations {answer.invalid_citations}")
    if answer.standalone_question:  # only set when a follow-up was actually rewritten
        notes.append(f"searched as: “{answer.standalone_question}”")
    st.caption(" · ".join(notes))


st.header("Chat with your documents")
if not st.session_state.messages:
    st.caption("Upload a PDF in the sidebar, then ask a question below.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(("🎙️ " if msg.get("voice") else "") + msg["content"])
        if msg.get("answer"):
            render_sources(msg["answer"])
        if msg.get("audio"):
            st.audio(msg["audio"], format="audio/wav")

typed = st.chat_input("Ask a question about your documents", disabled=not docs)
spoken = transcribe_new_recording(recording) if docs else None
question = typed or spoken

if question:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question, "voice": bool(spoken and not typed)})
    with st.chat_message("user"):
        st.markdown(("🎙️ " if spoken and not typed else "") + question)

    with st.chat_message("assistant"):
        status = st.status("Working…", expanded=False)
        box = st.empty()
        text, answer = "", None
        try:
            retriever = Retriever(embedder, store, top_k, min_score)
            generator = Generator(model, settings.ollama_host)
            for kind, payload in ask_stream(question, retriever, generator, history, doc_ids):
                if kind == "status":
                    status.update(label=payload)
                elif kind == "thinking":
                    status.update(label="Thinking…")
                elif kind == "token":
                    text += payload
                    box.markdown(text + "▌")
                elif kind == "done":
                    answer = payload
        except (EmbeddingError, GenerationError) as exc:
            status.update(label="Failed", state="error")
            box.error(f"{exc}\n\nIs Ollama running? (`ollama list` should work.)")
        else:
            status.update(label="Done", state="complete")
            box.markdown(answer.text)
            render_sources(answer)
            audio = None
            if speak:
                try:
                    with st.spinner("Generating speech…"):
                        audio = synthesize(answer.text, settings.tts_rate)
                    st.audio(audio, format="audio/wav", autoplay=True)
                except SpeechSynthesisError as exc:
                    st.warning(f"Could not read the answer aloud: {exc}")
            st.session_state.messages.append(
                {"role": "assistant", "content": answer.text, "answer": answer, "audio": audio}
            )
