"""The About panel and the creator credit may only claim what this repository really does."""

import pathlib
import re

from voicerag import about
from voicerag.config import CLOUDFLARE_URL, GROQ_URL, Settings

ROOT = pathlib.Path(__file__).resolve().parents[1]


def read(*parts):
    return (ROOT.joinpath(*parts)).read_text(encoding="utf-8")


def test_portfolio_link_is_https_and_the_only_one():
    assert re.fullmatch(r"https://[\w.-]+/", about.PORTFOLIO_URL)
    assert about.CREATOR == "Renil Immanuel"
    app = read("app.py")
    assert "about.PORTFOLIO_URL" in app and "netlify" not in app  # written in one place only
    assert 'target="_blank" rel="noopener noreferrer"' in app


def test_every_listed_technology_is_used():
    requirements, ui = read("requirements.txt"), " ".join(p.read_text(encoding="utf-8") for p in (ROOT / "ui").glob("*.js"))
    evidence = {
        "Python": (ROOT / "src" / "voicerag").is_dir(),
        "Streamlit": "streamlit==" in requirements,
        "Groq API": "groq.com" in GROQ_URL and Settings().llm_base_url == GROQ_URL and Settings().stt_base_url == GROQ_URL,
        "Cloudflare Workers AI": "cloudflare.com" in CLOUDFLARE_URL and "/ai/" in CLOUDFLARE_URL,
        "PyMuPDF": "pymupdf==" in requirements,
        "ChromaDB": "chromadb==" in requirements and "class KeywordIndex" in read("src", "voicerag", "retrieval.py"),
        "Web Speech API": "speechSynthesis" in ui,
        "JavaScript, CSS and SVG": (ROOT / "ui" / "theme.css").is_file() and any((ROOT / "ui" / "icons").glob("*.svg")),
    }
    assert [name for name, _ in about.TECHNOLOGY] == list(evidence)
    assert all(evidence.values()), [name for name, used in evidence.items() if not used]


def test_models_named_are_the_configured_ones():
    s = Settings()
    listed = dict(about.technology(s.llm_model, s.rewrite_model, s.stt_model, s.embed_model))
    assert "gpt-oss-120b" in listed["Groq API"] and "whisper" in listed["Groq API"] and "bge-m3" in listed["Cloudflare Workers AI"]
    assert "{" not in " ".join(listed.values())
