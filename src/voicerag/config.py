"""Central configuration. Every tunable value lives here, not scattered in code."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(f"VOICERAG_{name}", default)


@dataclass(frozen=True)
class Settings:
    """Immutable settings object; build with `Settings.from_env()`."""

    llm_model: str = "qwen3:4b"
    embed_model: str = "nomic-embed-text"
    ollama_host: str = "http://localhost:11434"

    chunk_size: int = 800  # max characters per chunk
    chunk_overlap: int = 150  # characters shared between neighbouring chunks
    top_k: int = 4  # passages retrieved per question

    data_dir: Path = field(default_factory=lambda: Path("data"))
    max_pdf_mb: int = 50

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @classmethod
    def from_env(cls) -> "Settings":
        """Read VOICERAG_* environment variables, falling back to defaults."""
        d = cls()
        return cls(
            llm_model=_env("LLM_MODEL", d.llm_model),
            embed_model=_env("EMBED_MODEL", d.embed_model),
            ollama_host=_env("OLLAMA_HOST", d.ollama_host),
            chunk_size=int(_env("CHUNK_SIZE", str(d.chunk_size))),
            chunk_overlap=int(_env("CHUNK_OVERLAP", str(d.chunk_overlap))),
            top_k=int(_env("TOP_K", str(d.top_k))),
            data_dir=Path(_env("DATA_DIR", str(d.data_dir))),
            max_pdf_mb=int(_env("MAX_PDF_MB", str(d.max_pdf_mb))),
        )
