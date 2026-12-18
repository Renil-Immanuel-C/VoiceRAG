"""Speech to text with a hosted Whisper model. Recordings stay in memory and are never saved."""

from __future__ import annotations

import base64
import binascii
import io
import logging
import wave

import numpy as np

from voicerag.config import Settings
from voicerag.limits import APP_LIMIT_MESSAGE, AppBudget
from voicerag.providers import PROVIDER_ERRORS, explain_error, make_client

logger = logging.getLogger(__name__)

MAX_AUDIO_BYTES = 24 * 1024 * 1024  # Groq's free plan accepts 25 MB
MIN_AUDIO_S = 0.3
# Loudness (RMS of 16-bit samples) of the loudest 0.1 s below which a recording counts as silent.
# Whisper invents text such as "Thank you." for silence, so silence must not be sent.
SILENCE_RMS = 150


class TranscriptionError(Exception):
    """Audio could not be transcribed (empty, unsupported, too long, service unavailable)."""


def inspect_wav(audio: bytes, max_seconds: float) -> bool:
    """Check a recording before sending it. Returns False if it is silent.

    The browser recorder always produces 16-bit WAV, so nothing else is accepted.
    """
    if not audio:
        raise TranscriptionError("The recording is empty.")
    if len(audio) > MAX_AUDIO_BYTES:
        raise TranscriptionError("The recording is too large.")
    try:
        with wave.open(io.BytesIO(audio)) as w:
            rate, width, channels = w.getframerate(), w.getsampwidth(), w.getnchannels()
            frames = w.readframes(w.getnframes())
        if width != 2 or rate <= 0:
            raise ValueError("not 16-bit")
        samples = np.frombuffer(frames[: len(frames) // (2 * channels) * 2 * channels], dtype="<i2")
        samples = samples.reshape(-1, channels).mean(axis=1)
    except (wave.Error, EOFError, ValueError, ZeroDivisionError) as exc:
        raise TranscriptionError("The recording is in an unsupported format.") from exc

    seconds = len(samples) / rate
    if seconds > max_seconds:
        raise TranscriptionError(f"The recording is longer than {max_seconds:.0f} seconds. Please ask a shorter question.")
    if seconds < MIN_AUDIO_S:
        return False
    window = rate // 10
    blocks = samples[: len(samples) // window * window].reshape(-1, window)
    return bool(np.sqrt((blocks**2).mean(axis=1)).max() >= SILENCE_RMS)


def decode_turn(sent: object) -> tuple[str, bytes] | None:
    """A spoken turn from the browser (ui/purevoice.js): {"id": str, "audio": base64 WAV}. The data is untrusted, so
    anything else, base64 that doesn't decode, or audio larger than a transcription accepts gives None."""
    if not isinstance(sent, dict):
        return None
    turn_id, audio = sent.get("id"), sent.get("audio")
    if not (isinstance(turn_id, str) and turn_id and isinstance(audio, str)) or len(audio) > MAX_AUDIO_BYTES * 4 // 3 + 4:
        return None
    try:
        data = base64.b64decode(audio, validate=True)
    except (binascii.Error, ValueError):
        return None
    return (turn_id[:64], data) if data else None


class Transcriber:
    def __init__(
        self, model: str, client, language: str = "en", max_seconds: float = 60, budget: AppBudget | None = None
    ) -> None:
        self.model = model
        self._budget = budget  # shared with the answer models: one provider, one quota
        self.language = language  # setting it improves accuracy; "auto" lets Whisper detect it
        self.max_seconds = max_seconds
        self._client = client

    def transcribe(self, audio: bytes) -> str:
        """WAV bytes -> text. Returns "" if there was nothing to hear."""
        if not inspect_wav(audio, self.max_seconds):
            return ""
        if self._budget is not None and not self._budget.take():  # silence above costs nothing
            raise TranscriptionError(APP_LIMIT_MESSAGE)
        options = {} if self.language == "auto" else {"language": self.language}
        try:
            result = self._client.audio.transcriptions.create(
                model=self.model, file=("question.wav", audio, "audio/wav"), temperature=0, **options
            )
        except PROVIDER_ERRORS as exc:
            raise TranscriptionError(explain_error(exc, "speech recognition", self.model)) from exc
        text = " ".join((getattr(result, "text", "") or "").split())
        logger.info("Transcribed %d bytes of audio into %d characters", len(audio), len(text))
        return text


def make_transcriber(settings: Settings, budget: AppBudget | None = None) -> Transcriber:
    if not settings.stt_api_key:
        raise TranscriptionError("Speech recognition isn't configured (see .env.example).")
    client = make_client(settings.stt_base_url, settings.stt_api_key)
    return Transcriber(settings.stt_model, client, settings.stt_language, settings.max_audio_s, budget)
