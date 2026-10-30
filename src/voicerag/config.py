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
    # Passages below this cosine similarity are dropped; if none remain the LLM is not called.
    # 0.58 sits between the highest off-topic score (0.566) and the lowest answerable score
    # (0.619) measured in docs/EVALUATION.md. Calibrated on one corpus; re-tune for yours.
    min_score: float = 0.58

    data_dir: Path = field(default_factory=lambda: Path("data"))
    max_pdf_mb: int = 50

    # Speech. Whisper runs on CPU by default so the GPU stays free for the LLM.
    stt_model: str = "small"  # tiny | base | small | medium: bigger = more accurate, slower
    stt_device: str = "cpu"
    stt_compute_type: str = "int8"
    stt_language: str = "en"
    tts_rate: int = 175  # words per minute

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
            min_score=float(_env("MIN_SCORE", str(d.min_score))),
            data_dir=Path(_env("DATA_DIR", str(d.data_dir))),
            max_pdf_mb=int(_env("MAX_PDF_MB", str(d.max_pdf_mb))),
            stt_model=_env("STT_MODEL", d.stt_model),
            stt_device=_env("STT_DEVICE", d.stt_device),
            stt_compute_type=_env("STT_COMPUTE_TYPE", d.stt_compute_type),
            stt_language=_env("STT_LANGUAGE", d.stt_language),
            tts_rate=int(_env("TTS_RATE", str(d.tts_rate))),
        )
