"""Central configuration. Every tunable value lives here, not scattered in code."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"  # project root; gitignored, holds the API keys

GROQ_URL = "https://api.groq.com/openai/v1"
CLOUDFLARE_URL = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1"


@dataclass(frozen=True)
class Settings:
    """Immutable settings object; build with `Settings.from_env()`.

    Each AI service is a base URL, a key and a model, and speaks the OpenAI-compatible API. Another
    provider that offers that API can be used by changing these values only.
    """

    # Answers and follow-up rewriting (Groq). Keys use repr=False so they cannot end up in logs.
    llm_base_url: str = GROQ_URL
    llm_api_key: str = field(default="", repr=False)
    llm_model: str = "openai/gpt-oss-120b"
    # Groq's daily limits are per model, so a separate small model saves the answer model's quota.
    rewrite_model: str = "openai/gpt-oss-20b"

    # Embeddings (Cloudflare Workers AI)
    embed_base_url: str = ""
    embed_api_key: str = field(default="", repr=False)
    embed_model: str = "@cf/baai/bge-m3"

    # Speech to text (Groq)
    stt_base_url: str = GROQ_URL
    stt_api_key: str = field(default="", repr=False)
    stt_model: str = "whisper-large-v3-turbo"
    stt_language: str = "en"

    chunk_size: int = 800  # max characters per chunk
    chunk_overlap: int = 150  # characters shared between neighbouring chunks
    top_k: int = 4  # passages retrieved per question
    # Passages below this cosine similarity need strong keyword evidence to be used. The value belongs to
    # the embedding model above and was measured in docs/EVALUATION.md; re-measure it if you change the model.
    min_score: float = 0.50

    # Limits for untrusted input and shared free-tier quotas
    max_pdf_mb: int = 25  # keep in step with maxUploadSize in .streamlit/config.toml
    max_pages: int = 400
    max_chunks: int = 2000  # per document
    max_documents: int = 5  # per session, across all its chats: this caps the memory one visitor can use
    max_chats: int = 5  # per session
    pdf_timeout_s: int = 60
    max_audio_s: int = 60
    questions_per_day: int = 20  # per visitor and UTC day; a soft limit, see limits.py
    max_questions_per_hour: int = 20  # attempts per session, including failed ones; also applied to recordings
    # Requests to the AI provider (answers, request sorting, transcriptions) by all visitors together per UTC day, so the app
    # can't use up a free quota that other projects share. In memory: a restart starts it again. 0 means no limit.
    llm_requests_per_day: int = 300

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")

    def missing_keys(self) -> list[str]:
        """Names of required variables that are not set (never their values)."""
        missing = []
        if not self.llm_api_key:
            missing.append("GROQ_API_KEY")
        if not self.embed_base_url:
            missing.append("CLOUDFLARE_ACCOUNT_ID")
        if not self.embed_api_key:
            missing.append("CLOUDFLARE_API_TOKEN")
        return missing

    @classmethod
    def from_env(cls) -> "Settings":
        """Read settings from the process environment, then the .env file, then defaults."""
        d = cls()
        values = {**dotenv_values(ENV_FILE), **os.environ}

        def get(name: str, default: str = "") -> str:
            return (values.get(name) or "").strip() or default

        def number(name: str, default):
            return type(default)(get(f"VOICERAG_{name}", str(default)))

        groq_key = get("GROQ_API_KEY")
        account = get("CLOUDFLARE_ACCOUNT_ID")
        return cls(
            llm_base_url=get("VOICERAG_LLM_BASE_URL", d.llm_base_url),
            llm_api_key=get("VOICERAG_LLM_API_KEY", groq_key),
            llm_model=get("VOICERAG_LLM_MODEL", d.llm_model),
            rewrite_model=get("VOICERAG_REWRITE_MODEL", d.rewrite_model),
            embed_base_url=get(
                "VOICERAG_EMBED_BASE_URL", CLOUDFLARE_URL.format(account_id=account) if account else ""
            ),
            embed_api_key=get("VOICERAG_EMBED_API_KEY", get("CLOUDFLARE_API_TOKEN")),
            embed_model=get("VOICERAG_EMBED_MODEL", d.embed_model),
            stt_base_url=get("VOICERAG_STT_BASE_URL", d.stt_base_url),
            stt_api_key=get("VOICERAG_STT_API_KEY", groq_key),
            stt_model=get("VOICERAG_STT_MODEL", d.stt_model),
            stt_language=get("VOICERAG_STT_LANGUAGE", d.stt_language),
            chunk_size=number("CHUNK_SIZE", d.chunk_size),
            chunk_overlap=number("CHUNK_OVERLAP", d.chunk_overlap),
            top_k=number("TOP_K", d.top_k),
            min_score=number("MIN_SCORE", d.min_score),
            max_pdf_mb=number("MAX_PDF_MB", d.max_pdf_mb),
            max_pages=number("MAX_PAGES", d.max_pages),
            max_chunks=number("MAX_CHUNKS", d.max_chunks),
            max_documents=number("MAX_DOCUMENTS", d.max_documents),
            max_chats=number("MAX_CHATS", d.max_chats),
            pdf_timeout_s=number("PDF_TIMEOUT_S", d.pdf_timeout_s),
            max_audio_s=number("MAX_AUDIO_S", d.max_audio_s),
            questions_per_day=number("QUESTIONS_PER_DAY", d.questions_per_day),
            max_questions_per_hour=number("MAX_QUESTIONS_PER_HOUR", d.max_questions_per_hour),
            llm_requests_per_day=number("LLM_REQUESTS_PER_DAY", d.llm_requests_per_day),
        )
