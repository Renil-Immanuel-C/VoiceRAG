"""VoiceRAG: voice-enabled question answering over PDF documents."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _version() -> str:
    """The number in the VERSION file, the only place it is written. Outside the source tree: the installed package's."""
    try:
        return (Path(__file__).resolve().parents[2] / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        try:
            return version("voicerag")
        except PackageNotFoundError:
            return "unknown"


__version__ = _version()
