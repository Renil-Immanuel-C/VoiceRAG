"""Hosted services: requests, responses and failures. All mocked; scripts/check_services.py makes real calls."""

import io
import logging
import wave
from types import SimpleNamespace as NS

import httpx2 as httpx
import numpy as np
import openai
import pytest

from voicerag import config
from voicerag.config import Settings
from voicerag.embeddings import ApiEmbedder, EmbeddingError, make_embedder
from voicerag.generation import GenerationError, Generator
from voicerag.llm import ApiChatModel, list_chat_models, make_generator
from voicerag.providers import explain_error, provider_name
from voicerag.speech_to_text import Transcriber, TranscriptionError

REQUEST = httpx.Request("POST", "https://api.test/accounts/private-account-id")


def api_error(cls, code, message="raw provider text"):
    return cls(message, response=httpx.Response(code, request=REQUEST), body=None)


FAILURES = [
    (api_error(openai.AuthenticationError, 401, "Incorrect key gsk_secret"), "rejected the app's API key"),
    (api_error(openai.RateLimitError, 429, "Limit 30 requests per minute"), "per-minute limit"),
    (api_error(openai.RateLimitError, 429, "Limit 100 requests per day (RPD)"), "should be back within a day"),
    (api_error(openai.RateLimitError, 429, "3036: used up your daily free allocation"), "should be back within a day"),
    (api_error(openai.InternalServerError, 503), "returned an error"),
    (api_error(openai.NotFoundError, 404, "model does not exist"), "could not use the model"),
    (api_error(openai.NotFoundError, 404, "could not route to the account"), "check its configuration"),
    (openai.APITimeoutError(request=REQUEST), "too long to respond"),
    (openai.APIConnectionError(request=REQUEST), "could not be reached"),
    (httpx.ReadError("dropped"), "could not be reached"),
]


@pytest.mark.parametrize("error, expected", FAILURES)
def test_errors_are_readable_and_never_show_or_log_provider_text(error, expected, caplog):
    with caplog.at_level(logging.DEBUG):
        message = explain_error(error, "answer", "some-model")
    assert expected in message
    for private in ("gsk_secret", "raw provider text", "private-account-id"):
        assert private not in message and private not in caplog.text


# ---- embeddings ------------------------------------------------------------------------
class StubEmbeddings:
    def __init__(self, error=None, transform=lambda data: data):
        self.calls, self.error, self.transform = [], error, transform
        self.embeddings = NS(create=self._create)

    def _create(self, model, input, encoding_format):
        if self.error:
            raise self.error
        self.calls.append(list(input))
        return NS(data=self.transform([NS(index=i, embedding=[float(len(t)), 1.0]) for i, t in enumerate(input)]))


def test_documents_are_batched_in_order_with_progress():
    stub, progress = StubEmbeddings(), []
    vectors = ApiEmbedder("m", stub, batch_size=2).embed_documents(
        ["a", "bb", "ccc", "dddd", "eeeee"], lambda done, total: progress.append((done, total))
    )
    assert [len(c) for c in stub.calls] == [2, 2, 1]
    assert [v[0] for v in vectors] == [1, 2, 3, 4, 5]
    assert progress == [(2, 5), (4, 5), (5, 5)]


def test_repeated_passages_are_embedded_once():
    stub = StubEmbeddings()
    vectors = ApiEmbedder("m", stub).embed_documents(["same", "other!", "same"])
    assert stub.calls == [["same", "other!"]] and vectors[0] == vectors[2]


def test_results_returned_out_of_order_are_sorted():
    stub = StubEmbeddings(transform=lambda d: d[::-1])
    assert [v[0] for v in ApiEmbedder("m", stub).embed_documents(["a", "bb", "ccc"])] == [1, 2, 3]


@pytest.mark.parametrize(
    "transform",
    [
        lambda d: d[:-1],
        lambda d: None,
        lambda d: [NS(index=0, embedding=[1.0]), NS(index=1, embedding=[1.0, 2.0])],
        lambda d: [NS(index=i, embedding=[float("nan"), 1.0]) for i in range(2)],
        lambda d: [NS(index=i, embedding=[0.0, 0.0]) for i in range(2)],
        lambda d: [NS(index=i, embedding=[]) for i in range(2)],
    ],
)
def test_unusable_embedding_responses_are_rejected(transform):
    with pytest.raises(EmbeddingError, match="unusable"):
        ApiEmbedder("m", StubEmbeddings(transform=transform)).embed_documents(["a", "b"])


def test_embedding_edge_cases():
    stub = StubEmbeddings()
    assert ApiEmbedder("m", stub).embed_documents([]) == [] and stub.calls == []
    with pytest.raises(EmbeddingError):
        ApiEmbedder("m", stub).embed_query("   ")


@pytest.mark.parametrize("error, expected", FAILURES)
def test_embedding_service_failures(error, expected):
    with pytest.raises(EmbeddingError, match=expected):
        ApiEmbedder("m", StubEmbeddings(error=error)).embed_query("q")


# ---- answers ---------------------------------------------------------------------------
class StubChat:
    """Replays (reasoning, content) pairs, then optionally fails."""

    def __init__(self, *parts, error=None):
        self.parts, self.error, self.requests = parts, error, []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, stream=False, **request):
        self.requests.append(request)
        messages = [NS(reasoning=r, content=c) for r, c in self.parts]
        if stream:
            return self._events(messages)
        if self.error:
            raise self.error
        return NS(choices=[NS(message=messages[0])] if messages else [])

    def _events(self, messages):
        for m in messages:
            yield NS(choices=[NS(delta=m)])
        if self.error:
            raise self.error
        yield NS(choices=[])  # a usage report has no choices


def test_stream_separates_reasoning_from_text():
    stub = StubChat(("hmm", None), (None, "Fact "), (None, "[1]"), (None, None))
    assert list(ApiChatModel("m", stub).stream([])) == [("thinking", ""), ("token", "Fact "), ("token", "[1]")]


def test_request_options():
    stub = StubChat((None, "x"))
    ApiChatModel("openai/gpt-oss-120b", stub).complete([])
    ApiChatModel("other", stub, max_tokens=99).complete([])
    first, second = stub.requests
    assert first["reasoning_effort"] == "low" and "reasoning_effort" not in second
    assert second["max_completion_tokens"] == 99


def test_empty_model_response_is_handled():
    assert ApiChatModel("m", StubChat()).complete([]) == ""


@pytest.mark.parametrize("error, expected", FAILURES)
def test_answer_service_failures_before_and_during_streaming(error, expected):
    with pytest.raises(GenerationError, match=expected):
        ApiChatModel("m", StubChat(error=error)).complete([])
    with pytest.raises(GenerationError, match=expected):
        list(ApiChatModel("m", StubChat((None, "Half"), error=error)).stream([]))


def test_failed_rewriting_falls_back_to_the_original_question():
    gen = Generator(ApiChatModel("m", StubChat(error=api_error(openai.RateLimitError, 429))))
    request = gen.understand("and then?", [{"role": "user", "content": "x"}], [])
    assert request.question == "and then?" and request.kind == "general"  # the strict evidence check still applies


def test_model_list_keeps_only_chat_models():
    models = [("z-chat", 131072), ("whisper", 448), ("a-chat", 131072), ("x-safeguard", 131072), ("odd", None)]
    stub = NS(models=NS(list=lambda: NS(data=[NS(id=i, context_window=c) for i, c in models])))
    assert list_chat_models(Settings(), client=stub) == ["a-chat", "z-chat"]


# ---- speech to text --------------------------------------------------------------------
def wav(seconds=1.0, amplitude=8000, rate=16000, width=2, channels=1) -> bytes:
    t = np.arange(int(seconds * rate)) / rate
    samples = (amplitude * np.sin(2 * np.pi * 220 * t)).astype("<i2").repeat(channels)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(samples.tobytes() if width == 2 else bytes(len(samples) * width))
    return out.getvalue()


class StubSpeech:
    def __init__(self, text="  What is\n transfer learning? ", error=None):
        self.text, self.error, self.requests = text, error, []
        self.audio = NS(transcriptions=NS(create=self._create))

    def _create(self, **request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return NS(text=self.text)


def test_recording_is_transcribed():
    stub = StubSpeech()
    assert Transcriber("whisper", stub).transcribe(wav()) == "What is transfer learning?"
    request = stub.requests[0]
    assert request["model"] == "whisper" and request["language"] == "en" and request["file"][0] == "question.wav"


def test_stereo_recording_and_language_detection():
    stub = StubSpeech()
    assert Transcriber("w", stub, language="auto").transcribe(wav(channels=2, rate=48000))
    assert "language" not in stub.requests[0]


@pytest.mark.parametrize("audio", [wav(amplitude=0), wav(amplitude=40), wav(seconds=0.1), wav(seconds=0)])
def test_silence_is_never_sent(audio):
    """Whisper answers silence with invented text such as "Thank you."."""
    stub = StubSpeech("Thank you.")
    assert Transcriber("w", stub).transcribe(audio) == "" and stub.requests == []


@pytest.mark.parametrize(
    "audio, expected",
    [
        (b"", "empty"),
        (b"not audio at all", "unsupported format"),
        (b"ID3\x04" + bytes(500), "unsupported format"),
        (wav()[:30], "unsupported format"),
        (wav(width=1), "unsupported format"),
        (wav(seconds=5), "longer than 3 seconds"),
    ],
)
def test_bad_recordings_are_rejected_before_sending(audio, expected):
    stub = StubSpeech()
    with pytest.raises(TranscriptionError, match=expected):
        Transcriber("w", stub, max_seconds=3).transcribe(audio)
    assert stub.requests == []


@pytest.mark.parametrize("error, expected", FAILURES)
def test_speech_service_failures(error, expected):
    with pytest.raises(TranscriptionError, match=expected):
        Transcriber("w", StubSpeech(error=error)).transcribe(wav())


# ---- settings --------------------------------------------------------------------------
def test_missing_configuration_is_explained():
    assert Settings.from_env().missing_keys() == ["GROQ_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"]
    with pytest.raises(EmbeddingError, match="configured"):
        make_embedder(Settings())
    with pytest.raises(GenerationError, match="configured"):
        make_generator(Settings())


def test_env_file_is_read_and_the_process_environment_wins(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("GROQ_API_KEY=groq-secret\nCLOUDFLARE_ACCOUNT_ID=acc\nCLOUDFLARE_API_TOKEN=cf-secret\nVOICERAG_TOP_K=7\n")
    monkeypatch.setattr(config, "ENV_FILE", env)
    monkeypatch.setenv("VOICERAG_TOP_K", "5")
    s = Settings.from_env()
    assert s.missing_keys() == [] and s.top_k == 5
    assert s.llm_api_key == s.stt_api_key == "groq-secret" and s.embed_api_key == "cf-secret"
    assert s.embed_base_url == "https://api.cloudflare.com/client/v4/accounts/acc/ai/v1"
    assert "secret" not in repr(s)


def test_providers_can_be_changed_by_configuration(monkeypatch):
    monkeypatch.setenv("VOICERAG_LLM_BASE_URL", "https://llm.test/v1")
    monkeypatch.setenv("VOICERAG_LLM_API_KEY", "a")
    monkeypatch.setenv("VOICERAG_LLM_MODEL", "their-model")
    monkeypatch.setenv("VOICERAG_EMBED_BASE_URL", "https://embed.test/v1")
    monkeypatch.setenv("VOICERAG_EMBED_API_KEY", "b")
    s = Settings.from_env()
    assert s.missing_keys() == []
    assert str(make_embedder(s)._client.base_url) == "https://embed.test/v1/"
    assert make_generator(s)._chat.model == "their-model"
    assert provider_name(s.llm_base_url) == "llm.test" and provider_name(Settings().llm_base_url) == "Groq"


# ---- the app-wide daily budget -------------------------------------------------------
def test_no_request_is_sent_once_the_app_budget_is_used_up():
    from voicerag.limits import APP_LIMIT_MESSAGE, AppBudget

    budget = AppBudget(2)
    stub = StubChat((None, "Fact [1]"))
    model = ApiChatModel("m", stub, budget=budget)
    model.complete([])
    assert list(model.stream([])) == [("token", "Fact [1]")]
    with pytest.raises(GenerationError, match="usage limit for today"):
        model.complete([])
    with pytest.raises(GenerationError) as raised:
        list(model.stream([]))
    assert str(raised.value) == APP_LIMIT_MESSAGE and len(stub.requests) == 2


def test_transcriptions_share_the_budget_but_silence_costs_nothing():
    from voicerag.limits import AppBudget

    budget = AppBudget(1)
    stub = StubSpeech()
    speech = Transcriber("w", stub, budget=budget)
    assert speech.transcribe(wav(amplitude=0)) == "" and not budget.exhausted  # silent: nothing sent, nothing counted
    assert speech.transcribe(wav()) == "What is transfer learning?"
    with pytest.raises(TranscriptionError, match="usage limit"):
        speech.transcribe(wav())
    assert len(stub.requests) == 1


def test_without_a_budget_nothing_changes():
    stub = StubChat((None, "x"))
    assert all(ApiChatModel("m", stub).complete([]) == "x" for _ in range(50))


def test_spoken_turns_from_the_browser_are_checked():
    import base64

    from voicerag.speech_to_text import MAX_AUDIO_BYTES, decode_turn

    audio = wav()
    assert decode_turn({"id": "t1", "audio": base64.b64encode(audio).decode()}) == ("t1", audio)
    assert decode_turn({"id": "x" * 500, "audio": base64.b64encode(b"RIFF").decode()})[0] == "x" * 64
    for bad in (None, "text", [], {"id": "t"}, {"audio": "UklGRg=="}, {"id": 5, "audio": "UklGRg=="}, {"id": "t", "audio": "not base64!"},
                {"id": "t", "audio": ""}, {"id": "", "audio": "UklGRg=="}, {"id": "t", "audio": "A" * (MAX_AUDIO_BYTES * 2)}):
        assert decode_turn(bad) is None, bad
