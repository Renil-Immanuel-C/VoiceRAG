"""Local text-to-speech using the operating system's voices (pyttsx3 / Windows SAPI5)."""

from __future__ import annotations

import logging
import os
import re
import tempfile
import threading

logger = logging.getLogger(__name__)

MAX_SPOKEN_CHARS = 1200  # long answers take long to synthesise; speak the beginning
_CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
_MARKDOWN = re.compile(r"[*_`#>]+")
_LOCK = threading.Lock()  # SAPI engines are not safe to use concurrently


class SpeechSynthesisError(Exception):
    """Speech could not be generated."""


def prepare_for_speech(text: str, limit: int = MAX_SPOKEN_CHARS) -> str:
    """Remove things that sound wrong aloud: [1] markers, markdown symbols, long tails."""
    text = _CITATION.sub("", text)
    text = _MARKDOWN.sub("", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text).strip()  # "examples ." left by a removed [1]
    if len(text) > limit:
        cut = text[:limit]
        end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        text = cut[: end + 1] if end > limit // 2 else cut
    return text


def _default_engine():
    import pyttsx3

    return pyttsx3.init()


def synthesize(text: str, rate: int = 175, engine_factory=_default_engine) -> bytes:
    """Text -> WAV bytes. Raises SpeechSynthesisError if there is nothing to say or it fails."""
    spoken = prepare_for_speech(text)
    if not spoken:
        raise SpeechSynthesisError("Nothing to speak")

    result: dict = {}

    def work() -> None:
        # A fresh engine per call, in its own thread: reusing one engine across
        # Streamlit's script threads makes pyttsx3 hang or raise COM errors.
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            engine = engine_factory()
            engine.setProperty("rate", rate)
            engine.save_to_file(spoken, path)
            engine.runAndWait()
            engine.stop()
            with open(path, "rb") as f:
                result["audio"] = f.read()
        except Exception as exc:
            result["error"] = exc
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

    with _LOCK:
        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        thread.join(timeout=60)
        if thread.is_alive():
            raise SpeechSynthesisError("Speech synthesis timed out")

    if "error" in result:
        raise SpeechSynthesisError(f"Speech synthesis failed: {result['error']}") from result["error"]
    if len(result.get("audio", b"")) < 100:
        raise SpeechSynthesisError("Speech engine produced no audio")
    return result["audio"]
