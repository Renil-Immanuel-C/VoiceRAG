"""Facts about the product for the About page and the creator credit. Change the creator's link here only.

Everything listed must be true of this repository: tests/test_about.py checks the technologies against requirements.txt
and the code, so a claim can't outlive the thing it describes.
"""

from __future__ import annotations

NAME = "VoiceRAG"
MOTTO = ("Your documents.", "Your answers.", "Your voice.")
DESCRIPTION = (
    "VoiceRAG answers questions about your PDFs. Each answer is written only from passages it found in your documents, "
    "and it names the page each statement comes from. You can type or speak your questions and have the answers read aloud."
)

CREATOR = "Renil Immanuel"
PORTFOLIO_URL = "https://renilimmanuel.netlify.app/"

CAPABILITIES = (
    ("PDF document intelligence", "Reads the text of your PDFs and splits it into passages that can be searched."),
    ("Conversational document search", "Follow-up questions are understood in the context of the conversation."),
    ("Evidence-backed answers", "Answers cite page numbers. Without enough evidence, VoiceRAG says so instead of guessing."),
    ("Speech to text", "Record a question; the transcript appears in the chat box for you to check before sending."),
    ("Text to speech", "Answers are read aloud by a voice installed on your own device."),
    ("PureVoice", "A spoken conversation about your documents, one turn at a time: ask, hear the answer, ask again."),
    ("Source inspection", "Every answer lists its passages by document and page; a citation opens the passage it came from."),
    ("Temporary conversations", "Up to five conversations, each with its own documents, kept in memory only."),
)

# (what, what it does here). {llm} and the like are the configured models (see technology()). Checked by tests/test_about.py.
TECHNOLOGY = (
    ("Python", "The application and its document pipeline"),
    ("Streamlit", "The web interface"),
    ("Groq API", "Answers ({llm}), understanding requests ({rewrite}) and speech recognition ({stt})"),
    ("Cloudflare Workers AI", "Embeddings that make passages searchable ({embed})"),
    ("PyMuPDF", "Extracting text from PDFs"),
    ("ChromaDB", "In-memory vector search, alongside a keyword index"),
    ("Web Speech API", "Reading answers aloud in the browser"),
    ("JavaScript, CSS and SVG", "Interface behaviour, styling, the animated logo and Lucide icons"),
)


def technology(llm: str, rewrite: str, stt: str, embed: str) -> list[tuple[str, str]]:
    """The technology list with the models this deployment is configured to use."""
    short = {name: model.rpartition("/")[2] for name, model in {"llm": llm, "rewrite": rewrite, "stt": stt, "embed": embed}.items()}
    return [(what, does.format(**short)) for what, does in TECHNOLOGY]
