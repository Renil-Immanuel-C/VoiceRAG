"""Local speech-to-text with faster-whisper."""

from __future__ import annotations

import io
import logging
import time

logger = logging.getLogger(__name__)


class TranscriptionError(Exception):
    """Audio could not be transcribed (empty, undecodable, model failed to load)."""


class Transcriber:
    """Wraps a Whisper model. The model loads lazily on first use (it is slow and
    large), so constructing a Transcriber is cheap and tests can inject a fake."""

    def __init__(
        self,
        model_name: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str | None = "en",
        model=None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.language = language  # None = auto-detect (less reliable on short clips)
        self._model = model

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel  # heavy import, deferred

            t = time.perf_counter()
            try:
                self._model = WhisperModel(self.model_name, device=self.device, compute_type=self.compute_type)
            except Exception as exc:
                raise TranscriptionError(f"Could not load speech model '{self.model_name}': {exc}") from exc
            logger.info("Loaded Whisper '%s' in %.1fs", self.model_name, time.perf_counter() - t)
        return self._model

    def transcribe(self, audio: bytes, prompt: str | None = None) -> str:
        """Audio file bytes (WAV/MP3/...) -> text. Returns "" if no speech was detected.

        `prompt` biases decoding towards vocabulary, e.g. technical terms.
        """
        if not audio:
            raise TranscriptionError("No audio received")
        model = self._load()
        try:
            segments, _ = model.transcribe(
                io.BytesIO(audio),
                language=self.language,
                vad_filter=True,  # skip silence; prevents invented text on quiet clips
                initial_prompt=prompt,
            )
            text = " ".join(s.text.strip() for s in segments).strip()
        except Exception as exc:
            raise TranscriptionError(f"Could not transcribe audio: {exc}") from exc
        logger.info("Transcribed %d bytes of audio into %d characters", len(audio), len(text))
        return text
