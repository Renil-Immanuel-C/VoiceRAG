import io
import sys
import wave
from types import SimpleNamespace

import pytest

from voicerag.speech_to_text import Transcriber, TranscriptionError
from voicerag.text_to_speech import SpeechSynthesisError, prepare_for_speech, synthesize


# ---- speech-to-text (fake Whisper model) --------------------------------------------
class FakeWhisper:
    def __init__(self, texts=("hello", "world"), error=None):
        self.texts, self.error, self.kwargs = texts, error, None

    def transcribe(self, audio, **kwargs):
        if self.error:
            raise self.error
        self.kwargs = kwargs
        assert hasattr(audio, "read")  # bytes must be wrapped as a file-like object
        return (SimpleNamespace(text=f" {t} ") for t in self.texts), None


def test_segments_are_joined_and_trimmed():
    assert Transcriber(model=FakeWhisper()).transcribe(b"audio") == "hello world"


def test_options_passed_to_model():
    fake = FakeWhisper()
    Transcriber(language="en", model=fake).transcribe(b"audio", prompt="few-shot learning")
    assert fake.kwargs["language"] == "en" and fake.kwargs["vad_filter"] is True
    assert fake.kwargs["initial_prompt"] == "few-shot learning"


def test_silence_gives_empty_string():
    assert Transcriber(model=FakeWhisper(texts=())).transcribe(b"audio") == ""


def test_empty_audio_rejected():
    with pytest.raises(TranscriptionError):
        Transcriber(model=FakeWhisper()).transcribe(b"")


def test_model_failure_wrapped():
    with pytest.raises(TranscriptionError, match="Could not transcribe"):
        Transcriber(model=FakeWhisper(error=RuntimeError("bad codec"))).transcribe(b"x")


def test_model_is_not_loaded_until_needed():
    t = Transcriber(model_name="does-not-exist-model")  # constructing must not load anything
    assert t._model is None


# ---- text-to-speech ---------------------------------------------------------------------
def test_prepare_removes_citations_and_markdown():
    out = prepare_for_speech("**Few-shot** learning uses `k` examples [1][2, 3].\n\n# Done")
    assert out == "Few-shot learning uses k examples. Done"
    assert "[" not in out and "*" not in out


def test_prepare_truncates_at_sentence_boundary():
    text = "First sentence here. " * 100
    out = prepare_for_speech(text, limit=100)
    assert len(out) <= 100 and out.endswith(".")


class FakeEngine:
    def __init__(self, fail=False, write=True):
        self.fail, self.write, self.props, self.said = fail, write, {}, None

    def setProperty(self, k, v):
        self.props[k] = v

    def save_to_file(self, text, path):
        self.said, self.path = text, path

    def runAndWait(self):
        if self.fail:
            raise RuntimeError("COM error")
        if self.write:
            with open(self.path, "wb") as f:
                f.write(b"RIFF" + b"\0" * 200)

    def stop(self):
        pass


def test_synthesize_returns_audio_and_speaks_cleaned_text():
    eng = FakeEngine()
    audio = synthesize("Answer [1].", rate=150, engine_factory=lambda: eng)
    assert audio.startswith(b"RIFF") and eng.said == "Answer." and eng.props["rate"] == 150


def test_synthesize_rejects_empty_text():
    with pytest.raises(SpeechSynthesisError):
        synthesize("  [1]  ", engine_factory=FakeEngine)


def test_synthesize_engine_failure_wrapped():
    with pytest.raises(SpeechSynthesisError, match="failed"):
        synthesize("hello", engine_factory=lambda: FakeEngine(fail=True))


def test_synthesize_no_output_detected():
    with pytest.raises(SpeechSynthesisError, match="no audio"):
        synthesize("hello", engine_factory=lambda: FakeEngine(write=False))


@pytest.mark.skipif(sys.platform != "win32", reason="uses Windows SAPI voices")
def test_real_windows_voice_produces_valid_wav_twice():
    for _ in range(2):  # calling twice catches pyttsx3's classic hang-on-second-use bug
        audio = synthesize("Testing the voice engine.")
        with wave.open(io.BytesIO(audio)) as w:
            assert w.getnframes() / w.getframerate() > 0.5
